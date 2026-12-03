"""Correctness against scikit-learn, in layers (spec 01, §7.2; decisions 0001 and 0006).

1. d = 1: the tree is identical to sklearn's, field by field.
2. d > 1: every internal node takes a split of maximum gain and every leaf stops by the
   same rule as sklearn, checked node by node with sklearn stumps.
3. max_features < d: test accuracy matches sklearn's in distribution.

Everything runs by default (about a minute). The full grids are marked ``slow`` so a
quick iteration can skip them with ``-m "not slow"``; the remaining subset covers every
value of every hyperparameter.
"""

import itertools

import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer, load_iris, load_wine
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier as SkDecisionTreeClassifier

from gwtree import DecisionTreeClassifier
from gwtree._splitter import node_candidate_splits
from gwtree._tree import EPSILON, TREE_LEAF

TIE_ATOL = 1e-12

GRID = list(
    itertools.product(
        [None, 1, 3, 8],  # max_depth
        [2, 10, 0.05],  # min_samples_split
        [1, 5, 0.02],  # min_samples_leaf
        [0.0, 0.01],  # min_impurity_decrease
    )
)
# Default subset: every value of every hyperparameter appears at least once.
FAST_GRID = [
    (None, 2, 1, 0.0),
    (3, 10, 5, 0.0),
    (8, 0.05, 0.02, 0.01),
    (1, 2, 5, 0.01),
    (None, 10, 0.02, 0.01),
]


def grid_params(fast_grid, full_grid=GRID):
    """Parametrize over the fast subset, plus the rest of the grid marked slow."""
    fast = set(fast_grid)
    return [pytest.param(*p) for p in fast_grid] + [
        pytest.param(*p, marks=pytest.mark.slow) for p in full_grid if p not in fast
    ]


def hyperparameters(max_depth, min_samples_split, min_samples_leaf, min_impurity_decrease):
    return {
        "max_depth": max_depth,
        "min_samples_split": min_samples_split,
        "min_samples_leaf": min_samples_leaf,
        "min_impurity_decrease": min_impurity_decrease,
    }


def synthetic(n, d, n_classes, seed):
    """Normal features and a non-linear rule with 15 % label noise."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    score = np.sin(2.0 * X[:, 0]) + X[:, min(1, d - 1)] * X[:, d - 1]
    y = np.floor((score - score.min()) / (np.ptp(score) + 1e-9) * n_classes).astype(int)
    flip = rng.random(n) < 0.15
    y[flip] = rng.integers(0, n_classes, flip.sum())
    return X, y


def bootstrap_weights(n, seed):
    rng = np.random.default_rng(seed + 10_000)
    return np.bincount(rng.integers(0, n, n), minlength=n).astype(np.float64)


def fit_both(X, y, w, params):
    ours = DecisionTreeClassifier(random_state=0, **params).fit(X, y, sample_weight=w)
    ref = SkDecisionTreeClassifier(criterion="gini", random_state=0, **params)
    return ours, ref.fit(X, y, sample_weight=w)


# --- layer 1: identical trees with one feature ------------------------------------------


@pytest.mark.parametrize("weighted", [False, True], ids=["unweighted", "bootstrap"])
@pytest.mark.parametrize("n_classes", [2, 3, 5])
@pytest.mark.parametrize("n", [50, 300, 1000])
@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize(
    ("max_depth", "min_samples_split", "min_samples_leaf", "min_impurity_decrease"),
    grid_params(FAST_GRID),
)
def test_layer1_identical_tree_with_one_feature(
    max_depth,
    min_samples_split,
    min_samples_leaf,
    min_impurity_decrease,
    seed,
    n,
    n_classes,
    weighted,
):
    params = hyperparameters(max_depth, min_samples_split, min_samples_leaf, min_impurity_decrease)
    X, y = synthetic(n + 200, 1, n_classes, seed)
    X_train, X_test, y_train = X[:n], X[n:], y[:n]
    w = bootstrap_weights(n, seed) if weighted else None
    ours, ref = fit_both(X_train, y_train, w, params)
    a, b = ours.tree_, ref.tree_

    assert a.node_count == b.node_count
    assert a.max_depth == b.max_depth
    for field in [
        "children_left",
        "children_right",
        "feature",
        "n_node_samples",
        "weighted_n_node_samples",
    ]:
        np.testing.assert_array_equal(getattr(a, field), getattr(b, field), err_msg=field)
    np.testing.assert_allclose(a.threshold, b.threshold, rtol=0, atol=1e-12)
    np.testing.assert_allclose(a.impurity, b.impurity, rtol=0, atol=1e-12)
    np.testing.assert_allclose(a.value, b.value[:, 0, :], rtol=0, atol=1e-12)
    np.testing.assert_allclose(ours.predict_proba(X_test), ref.predict_proba(X_test), atol=1e-12)
    np.testing.assert_array_equal(ours.predict(X_test), ref.predict(X_test))
    np.testing.assert_allclose(
        ours.feature_importances_, ref.feature_importances_, rtol=0, atol=1e-12
    )


# --- layer 2: node-by-node oracle with several features ---------------------------------


def node_rows(tree, X, rows):
    """Rows of ``X`` (among ``rows``) that reach each node, following our tree."""
    out = [None] * tree.node_count
    stack = [(0, rows)]
    while stack:
        node, r = stack.pop()
        out[node] = r
        if tree.children_left[node] != TREE_LEAF:
            left = X[r, tree.feature[node]] <= tree.threshold[node]
            stack.append((tree.children_left[node], r[left]))
            stack.append((tree.children_right[node], r[~left]))
    return out


def split_gain(t, node):
    """Local gain of the split at ``node`` of a tree, from its stored arrays."""
    left, right = t.children_left[node], t.children_right[node]
    w = t.weighted_n_node_samples
    return t.impurity[node] - (w[left] * t.impurity[left] + w[right] * t.impurity[right]) / w[node]


def improvement(t, node, weighted_n_samples):
    """sklearn's ``impurity_improvement`` of the split at ``node``, from a tree's arrays."""
    left, right = t.children_left[node], t.children_right[node]
    wn = t.weighted_n_node_samples
    return (wn[node] / weighted_n_samples) * (
        t.impurity[node]
        - wn[right] / wn[node] * t.impurity[right]
        - wn[left] / wn[node] * t.impurity[left]
    )


def check_node_by_node(X, y, w, params, ours=None):
    """Layer 2 on ``ours``, or on a tree fitted here when it is None.

    ``ours`` must have been fitted on ``X, y`` with weights ``w`` and ``params`` (the forest
    tests pass each of its trees, spec 03 §5.2).
    """
    X = np.asarray(X, dtype=np.float32)
    w = np.ones(len(y)) if w is None else w
    if ours is None:
        ours = DecisionTreeClassifier(random_state=0, **params).fit(X, y, sample_weight=w)
    tree, n_samples = ours.tree_, X.shape[0]
    _, y_enc = np.unique(y, return_inverse=True)
    weighted_n_samples = w.sum()

    msl = params["min_samples_leaf"]
    msl = msl if isinstance(msl, int) else int(np.ceil(msl * n_samples))
    mss = params["min_samples_split"]
    mss = mss if isinstance(mss, int) else max(2, int(np.ceil(mss * n_samples)))
    mss = max(mss, 2 * msl)
    max_depth = params["max_depth"]
    depth = np.zeros(tree.node_count, dtype=int)
    for node in range(tree.node_count):
        if tree.children_left[node] != TREE_LEAF:
            depth[tree.children_left[node]] = depth[tree.children_right[node]] = depth[node] + 1

    rows_of = node_rows(tree, X, np.flatnonzero(w > 0))
    min_impurity_decrease = params["min_impurity_decrease"]
    for node, rows in enumerate(rows_of):
        # Every node, leaves before the search included: counts, weight, value and
        # impurity recomputed from the rows that reach it, independently of our code.
        assert len(rows) == tree.n_node_samples[node]
        wcounts = np.bincount(y_enc[rows], weights=w[rows], minlength=tree.value.shape[1])
        assert tree.weighted_n_node_samples[node] == w[rows].sum()
        p = wcounts / wcounts.sum()
        np.testing.assert_allclose(tree.value[node], p, rtol=0, atol=1e-12)
        np.testing.assert_allclose(tree.impurity[node], (p * (1 - p)).sum(), rtol=0, atol=1e-12)

        is_leaf = tree.children_left[node] == TREE_LEAF
        stopped_before_search = (
            (max_depth is not None and depth[node] >= max_depth)
            or len(rows) < mss
            or len(rows) < 2 * msl
            or tree.impurity[node] <= EPSILON
        )
        if is_leaf and stopped_before_search:
            continue
        assert not stopped_before_search, f"node {node} split although a stopping rule held"

        stump = SkDecisionTreeClassifier(max_depth=1, min_samples_leaf=msl, random_state=0)
        stump.fit(X[rows], y_enc[rows], sample_weight=w[rows])
        s = stump.tree_
        node_value = np.zeros(tree.value.shape[1])
        node_value[stump.classes_] = s.value[0, 0]
        np.testing.assert_allclose(tree.impurity[node], s.impurity[0], rtol=0, atol=1e-12)
        np.testing.assert_allclose(tree.value[node], node_value, rtol=0, atol=1e-12)

        if is_leaf:
            # Either no valid split, or the best one fails min_impurity_decrease.
            if s.node_count == 1:
                continue
            # TIE_ATOL: the stump may take another tied split, whose improvement can differ
            # from ours in the last bits right at the boundary.
            assert (
                improvement(s, 0, weighted_n_samples) + EPSILON < min_impurity_decrease + TIE_ATOL
            ), f"leaf {node} has a split that sklearn would take"
            continue

        assert s.node_count == 3, f"node {node} split but sklearn's stump does not"
        assert (
            improvement(tree, node, weighted_n_samples) + EPSILON
            >= min_impurity_decrease - TIE_ATOL
        ), f"node {node} split although its improvement is below min_impurity_decrease"
        np.testing.assert_allclose(split_gain(tree, node), split_gain(s, 0), rtol=0, atol=TIE_ATOL)
        candidates = node_candidate_splits(
            X,
            y_enc.astype(np.intp),
            w,
            rows,
            n_classes=tree.value.shape[1],
            max_features=X.shape[1],
            min_samples_leaf=msl,
            rng=np.random.default_rng(0),
        )
        tied = candidates.gain >= candidates.gain.max() - TIE_ATOL
        tied_splits = set(
            zip(candidates.feature[tied].tolist(), candidates.threshold[tied].tolist(), strict=True)
        )
        assert (int(s.feature[0]), float(s.threshold[0])) in tied_splits
        assert (int(tree.feature[node]), float(tree.threshold[node])) in tied_splits
    return ours


@pytest.mark.parametrize("weighted", [False, True], ids=["unweighted", "bootstrap"])
@pytest.mark.parametrize(("n", "d", "n_classes"), [(50, 5, 2), (300, 20, 3), (1000, 5, 5)])
@pytest.mark.parametrize(
    ("max_depth", "min_samples_split", "min_samples_leaf", "min_impurity_decrease"),
    grid_params(FAST_GRID),
)
def test_layer2_synthetic(
    max_depth, min_samples_split, min_samples_leaf, min_impurity_decrease, n, d, n_classes, weighted
):
    params = hyperparameters(max_depth, min_samples_split, min_samples_leaf, min_impurity_decrease)
    X, y = synthetic(n, d, n_classes, seed=d + n)
    w = bootstrap_weights(n, seed=d) if weighted else None
    check_node_by_node(X, y, w, params)


REAL_DATASETS = {"iris": load_iris, "breast_cancer": load_breast_cancer, "wine": load_wine}


@pytest.mark.parametrize("weighted", [False, True], ids=["unweighted", "bootstrap"])
@pytest.mark.parametrize("dataset", list(REAL_DATASETS))
@pytest.mark.parametrize(
    ("max_depth", "min_samples_split", "min_samples_leaf", "min_impurity_decrease"),
    grid_params(FAST_GRID),
)
def test_layer2_real(
    max_depth, min_samples_split, min_samples_leaf, min_impurity_decrease, dataset, weighted
):
    params = hyperparameters(max_depth, min_samples_split, min_samples_leaf, min_impurity_decrease)
    X, y = REAL_DATASETS[dataset](return_X_y=True)
    w = bootstrap_weights(len(y), seed=0) if weighted else None
    check_node_by_node(X, y, w, params)


@pytest.mark.parametrize("dataset", list(REAL_DATASETS))
def test_layer2_full_tree_train_accuracy_matches(dataset):
    X, y = REAL_DATASETS[dataset](return_X_y=True)
    ours, ref = fit_both(X, y, None, {})
    assert ours.score(X, y) == ref.score(X, y)


# --- layer 3: distribution with max_features < d ----------------------------------------


@pytest.mark.parametrize("dataset", list(REAL_DATASETS))
def test_layer3_accuracy_matches_in_distribution(dataset):
    # Criterion from decision 0006: paired difference within 3 standard errors.
    X, y = REAL_DATASETS[dataset](return_X_y=True)
    diffs = []
    for s in range(30):
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, stratify=y, random_state=s
        )
        ours = DecisionTreeClassifier(max_features="sqrt", random_state=s).fit(X_train, y_train)
        ref = SkDecisionTreeClassifier(max_features="sqrt", random_state=s).fit(X_train, y_train)
        diffs.append(ours.score(X_test, y_test) - ref.score(X_test, y_test))
    diffs = np.array(diffs)
    se = diffs.std(ddof=1) / np.sqrt(len(diffs))
    assert abs(diffs.mean()) <= 3 * se, f"mean diff {diffs.mean():.4f}, 3 SE = {3 * se:.4f}"

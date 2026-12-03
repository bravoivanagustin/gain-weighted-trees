"""Tests for the tree builder and fit validation (spec 01, §2, §3, §5.4 and §7.1)."""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from sklearn.datasets import load_breast_cancer

from gwtree import (
    BestSplitSelector,
    DecisionTreeClassifier,
    DietterichSelector,
    GainWeightedSelector,
    MultinomialSelector,
)
from gwtree._tree import TREE_LEAF, TREE_UNDEFINED

TREE_FIELDS = [
    "children_left",
    "children_right",
    "feature",
    "threshold",
    "impurity",
    "n_node_samples",
    "weighted_n_node_samples",
    "value",
    "n_candidates",
    "n_feature_candidates",
]


def assert_same_tree(a, b):
    assert a.node_count == b.node_count
    assert a.max_depth == b.max_depth
    for field in TREE_FIELDS:
        np.testing.assert_array_equal(getattr(a, field), getattr(b, field), err_msg=field)


def noisy_data(n=200, d=4, n_classes=3, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    y = ((X[:, 0] > 0).astype(int) + (X[:, 1] * X[:, 2] > 0.3)) % n_classes
    flip = rng.random(n) < 0.15
    y[flip] = rng.integers(0, n_classes, flip.sum())
    return X, y


# --- shape of the tree ------------------------------------------------------------------


def test_single_class_gives_one_leaf():
    X = np.arange(10.0)[:, None]
    tree = DecisionTreeClassifier().fit(X, np.full(10, 4)).tree_
    assert tree.node_count == 1
    assert tree.children_left[0] == TREE_LEAF
    assert tree.feature[0] == TREE_UNDEFINED
    assert tree.threshold[0] == -2.0
    assert tree.max_depth == 0


def test_single_sample():
    clf = DecisionTreeClassifier().fit([[1.0, 2.0]], [7])
    assert clf.tree_.node_count == 1
    assert clf.predict([[5.0, 5.0]])[0] == 7


def test_max_depth_one_has_at_most_three_nodes():
    X, y = noisy_data()
    tree = DecisionTreeClassifier(max_depth=1, random_state=0).fit(X, y).tree_
    assert tree.node_count == 3
    assert tree.max_depth == 1


@pytest.mark.parametrize("max_depth", [1, 2, 5])
def test_max_depth_is_respected(max_depth):
    X, y = noisy_data()
    clf = DecisionTreeClassifier(max_depth=max_depth, random_state=0).fit(X, y)
    assert clf.get_depth() <= max_depth


def test_nodes_are_in_preorder_left_first():
    X, y = noisy_data()
    tree = DecisionTreeClassifier(random_state=0).fit(X, y).tree_
    internal = np.flatnonzero(tree.children_left != TREE_LEAF)
    assert len(internal) > 5
    np.testing.assert_array_equal(tree.children_left[internal], internal + 1)
    assert np.all(tree.children_right[internal] > tree.children_left[internal])


@pytest.mark.parametrize("min_samples_leaf", [1, 3, 10, 0.05])
def test_no_leaf_smaller_than_min_samples_leaf(min_samples_leaf):
    X, y = noisy_data()
    clf = DecisionTreeClassifier(min_samples_leaf=min_samples_leaf, random_state=0).fit(X, y)
    tree = clf.tree_
    leaves = tree.children_left == TREE_LEAF
    absolute = min_samples_leaf if min_samples_leaf >= 1 else np.ceil(min_samples_leaf * len(y))
    assert tree.n_node_samples[leaves].min() >= absolute


def test_min_samples_split_blocks_small_nodes():
    X, y = noisy_data()
    tree = DecisionTreeClassifier(min_samples_split=40, random_state=0).fit(X, y).tree_
    internal = tree.children_left != TREE_LEAF
    assert tree.n_node_samples[internal].min() >= 40


def test_min_impurity_decrease_prunes():
    X, y = noisy_data()
    full = DecisionTreeClassifier(random_state=0).fit(X, y).tree_
    pruned = DecisionTreeClassifier(min_impurity_decrease=0.01, random_state=0).fit(X, y).tree_
    assert pruned.node_count < full.node_count


def test_keeps_splitting_with_zero_gain():
    # XOR: no single split at the root lowers Gini, yet sklearn splits (it does not stop
    # on gain <= 0) and the tree reaches pure leaves.
    X = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    y = np.array([0, 1, 1, 0])
    clf = DecisionTreeClassifier(random_state=0).fit(X, y)
    assert clf.tree_.node_count == 7
    assert clf.score(X, y) == 1.0


def test_value_holds_weighted_class_fractions():
    X = np.array([[0.0], [1.0], [2.0], [3.0]])
    tree = (
        DecisionTreeClassifier(max_depth=1).fit(X, [0, 0, 1, 1], sample_weight=[3, 1, 1, 1]).tree_
    )
    np.testing.assert_array_equal(tree.value[0], [4 / 6, 2 / 6])
    np.testing.assert_array_equal(tree.weighted_n_node_samples, [6.0, 4.0, 2.0])
    np.testing.assert_array_equal(tree.n_node_samples, [4, 2, 2])


def test_same_seed_is_bit_identical():
    X, y = noisy_data()
    a = DecisionTreeClassifier(max_features=2, random_state=3).fit(X, y).tree_
    b = DecisionTreeClassifier(max_features=2, random_state=3).fit(X, y).tree_
    assert_same_tree(a, b)


def test_generator_random_state_is_accepted():
    X, y = noisy_data()
    a = DecisionTreeClassifier(random_state=np.random.default_rng(5)).fit(X, y).tree_
    b = DecisionTreeClassifier(random_state=5).fit(X, y).tree_
    assert_same_tree(a, b)


# --- hyperparameter validation ----------------------------------------------------------


@pytest.mark.parametrize(
    "params",
    [
        {"max_depth": 0},
        {"max_depth": -1},
        {"min_samples_split": 1},
        {"min_samples_split": 0.0},
        {"min_samples_split": 1.5},
        {"min_samples_leaf": 0},
        {"min_samples_leaf": 1.0},
        {"min_impurity_decrease": -0.1},
        {"max_features": 0},
        {"max_features": 1.5},
        {"max_features": "auto"},
        {"random_state": -1},
        {"selector": "best"},
    ],
)
def test_invalid_hyperparameters_raise_value_error(params):
    X, y = noisy_data(n=20)
    with pytest.raises(ValueError):
        DecisionTreeClassifier(**params).fit(X, y)


def test_nan_and_inf_in_X_raise_value_error():
    X, y = noisy_data(n=20)
    for bad in (np.nan, np.inf):
        X_bad = X.copy()
        X_bad[3, 1] = bad
        with pytest.raises(ValueError):
            DecisionTreeClassifier().fit(X_bad, y)


# --- sample weights ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "sample_weight",
    [
        np.full(20, 0.5),  # not integer
        np.r_[-1.0, np.ones(19)],  # negative
        np.ones(19),  # wrong length
        np.zeros(20),  # all zero
        np.r_[np.nan, np.ones(19)],  # not finite
        np.ones((20, 1)),  # not 1-D
    ],
)
def test_invalid_sample_weight_raises_value_error(sample_weight):
    X, y = noisy_data(n=20)
    with pytest.raises(ValueError):
        DecisionTreeClassifier().fit(X, y, sample_weight=sample_weight)


def test_integer_valued_float_weights_are_accepted():
    X, y = noisy_data(n=20)
    DecisionTreeClassifier().fit(
        X, y, sample_weight=np.bincount(np.arange(20) % 7, minlength=20) * 1.0
    )


def test_unit_weights_equal_no_weights():
    X, y = noisy_data()
    a = DecisionTreeClassifier(random_state=0).fit(X, y).tree_
    b = DecisionTreeClassifier(random_state=0).fit(X, y, sample_weight=np.ones(len(y))).tree_
    assert_same_tree(a, b)


@pytest.mark.parametrize("params", [{}, {"min_samples_leaf": 3, "min_samples_split": 8}])
def test_zero_one_weights_equal_fitting_on_the_subset(params):
    X, y = noisy_data()
    w = (np.random.default_rng(1).random(len(y)) < 0.6).astype(float)
    keep = w > 0
    a = DecisionTreeClassifier(random_state=0, **params).fit(X, y, sample_weight=w)
    b = DecisionTreeClassifier(random_state=0, **params).fit(X[keep], y[keep])
    assert_same_tree(a.tree_, b.tree_)


def test_fractions_resolve_against_all_rows_including_zero_weight():
    X, y = noisy_data(n=100)
    w = np.r_[np.ones(50), np.zeros(50)]
    tree = DecisionTreeClassifier(min_samples_leaf=0.1).fit(X, y, sample_weight=w).tree_
    leaves = tree.children_left == TREE_LEAF
    assert tree.n_node_samples[leaves].min() >= 10  # ceil(0.1 * 100), not ceil(0.1 * 50)


def test_zero_weight_rows_do_not_enter_the_tree():
    X, y = noisy_data(n=50)
    w = np.r_[np.full(30, 2.0), np.zeros(20)]
    tree = DecisionTreeClassifier().fit(X, y, sample_weight=w).tree_
    assert tree.n_node_samples[0] == 30
    assert tree.weighted_n_node_samples[0] == 60.0


# --- properties ------------------------------------------------------------------------


@st.composite
def weighted_grid_data(draw):
    n = draw(st.integers(min_value=1, max_value=40))
    d = draw(st.integers(min_value=1, max_value=4))
    n_classes = draw(st.integers(min_value=1, max_value=4))
    # Integer grid: distinct values are far more than FEATURE_THRESHOLD apart.
    X = np.array(draw(st.lists(st.integers(0, 5), min_size=n * d, max_size=n * d)), dtype=float)
    X = X.reshape(n, d)
    y = np.array(draw(st.lists(st.integers(0, n_classes - 1), min_size=n, max_size=n)))
    w = np.array(draw(st.lists(st.integers(0, 3), min_size=n, max_size=n)), dtype=float)
    if w.sum() == 0:
        w[0] = 1.0
    seed = draw(st.integers(0, 2**16))
    return X, y, w, seed


@settings(max_examples=150, deadline=None)
@given(weighted_grid_data(), st.sampled_from([1, 2, 4]))
def test_children_add_up_to_parent(data, min_samples_leaf):
    X, y, w, seed = data
    clf = DecisionTreeClassifier(min_samples_leaf=min_samples_leaf, random_state=seed)
    tree = clf.fit(X, y, sample_weight=w).tree_
    internal = np.flatnonzero(tree.children_left != TREE_LEAF)
    left, right = tree.children_left[internal], tree.children_right[internal]
    np.testing.assert_array_equal(
        tree.n_node_samples[left] + tree.n_node_samples[right], tree.n_node_samples[internal]
    )
    np.testing.assert_array_equal(
        tree.weighted_n_node_samples[left] + tree.weighted_n_node_samples[right],
        tree.weighted_n_node_samples[internal],
    )
    # Every child of a split has min_samples_leaf rows; a root that is a leaf may have fewer.
    children_of_splits = np.r_[left, right]
    if children_of_splits.size:
        assert tree.n_node_samples[children_of_splits].min() >= min_samples_leaf


@settings(max_examples=150, deadline=None)
@given(weighted_grid_data())
def test_unconstrained_tree_fits_distinguishable_training_rows(data):
    X, y, w, seed = data
    keep = w > 0
    Xk, yk = X[keep], y[keep]
    # Rows that are equal in every feature but have different labels cannot be separated.
    _, row_id = np.unique(Xk, axis=0, return_inverse=True)
    if any(len(np.unique(yk[row_id == r])) > 1 for r in np.unique(row_id)):
        return
    clf = DecisionTreeClassifier(random_state=seed).fit(X, y, sample_weight=w)
    np.testing.assert_array_equal(clf.predict(Xk), yk)


@pytest.mark.parametrize(
    ("max_features", "expected"),
    [(None, 10), ("sqrt", 3), ("log2", 3), (4, 4), (0.25, 2), (0.01, 1), (1.0, 10)],
)
def test_max_features_resolution(max_features, expected):
    # Same rules as sklearn's _classes.py for d = 10.
    X, y = noisy_data(n=30, d=10)
    clf = DecisionTreeClassifier(max_features=max_features).fit(X, y)
    assert clf._resolve_max_features() == expected


def test_max_features_above_n_features_raises_value_error():
    X, y = noisy_data(n=30, d=4)
    with pytest.raises(ValueError, match="max_features"):
        DecisionTreeClassifier(max_features=5).fit(X, y)


def test_fractional_min_samples_split():
    X, y = noisy_data(n=100)
    tree = DecisionTreeClassifier(min_samples_split=0.3, random_state=0).fit(X, y).tree_
    internal = tree.children_left != TREE_LEAF
    assert tree.n_node_samples[internal].min() >= 30  # ceil(0.3 * 100)


# --- the training split must agree with apply ---------------------------------------------


def odd_mantissa_neighbours():
    # lo has an odd mantissa: the float64 midpoint of (lo, hi) rounds to hi in float32, so a
    # comparison done in float32 would send both values to the left.
    lo = np.nextafter(np.float32(1000.0), np.float32(np.inf))
    hi = np.nextafter(lo, np.float32(np.inf))
    return lo, hi


def test_threshold_between_neighbouring_float32_values():
    lo, hi = odd_mantissa_neighbours()
    clf = DecisionTreeClassifier().fit(np.array([[lo], [hi], [hi]]), [0, 1, 1])
    assert clf.tree_.node_count == 3
    np.testing.assert_array_equal(clf.tree_.n_node_samples, [3, 1, 2])
    np.testing.assert_array_equal(clf.predict(np.array([[lo], [hi]])), [0, 1])


@settings(max_examples=100, deadline=None)
@given(weighted_grid_data(), st.sampled_from([1, 3]))
def test_training_rows_reach_the_leaves_the_builder_put_them_in(data, min_samples_leaf):
    X, y, w, seed = data
    # Grid values plus tiny float32 offsets, to exercise thresholds between close values.
    lo, hi = odd_mantissa_neighbours()
    X = X * (hi - lo) + lo
    clf = DecisionTreeClassifier(min_samples_leaf=min_samples_leaf, random_state=seed)
    tree = clf.fit(X, y, sample_weight=w).tree_
    keep = w > 0
    leaves = clf.apply(X[keep])
    counts = np.bincount(leaves, minlength=tree.node_count)
    weights = np.bincount(leaves, weights=w[keep], minlength=tree.node_count)
    is_leaf = tree.children_left == TREE_LEAF
    np.testing.assert_array_equal(counts[is_leaf], tree.n_node_samples[is_leaf])
    np.testing.assert_array_equal(weights[is_leaf], tree.weighted_n_node_samples[is_leaf])


# --- phase 2: selectors in the builder (spec 02, §3 and §6.3) -----------------------------


class RecordingSelector:
    """BestSplitSelector that records the candidates' weight_fraction at each split."""

    def __init__(self):
        self.fractions = []

    def select(self, candidates, rng):
        self.fractions.append(candidates.weight_fraction)
        return BestSplitSelector().select(candidates, rng)


def test_candidates_carry_the_node_weight_fraction():
    X, y = noisy_data()
    w = np.random.default_rng(1).integers(0, 4, size=len(y))
    selector = RecordingSelector()
    tree = DecisionTreeClassifier(selector=selector, random_state=0).fit(X, y, w).tree_
    internal = tree.children_left != TREE_LEAF
    expected = tree.weighted_n_node_samples[internal] / tree.weighted_n_node_samples[0]
    np.testing.assert_array_equal(selector.fractions, expected)
    assert selector.fractions[0] == 1.0


# Selectors whose exact greedy limit must grow the phase 1 tree (spec 02, §2 and §6.3).
GREEDY_LIMITS = [
    GainWeightedSelector(temperature=0.0),
    GainWeightedSelector(temperature=0.0, top_k=3, top_p=0.5, scale="weight"),
    DietterichSelector(k=1),
]


@pytest.mark.parametrize("max_features", [None, "sqrt"])
@pytest.mark.parametrize("greedy", GREEDY_LIMITS, ids=repr)
def test_greedy_limit_grows_the_phase_1_tree(max_features, greedy):
    X, y = load_breast_cancer(return_X_y=True)
    kwargs = {"max_features": max_features, "random_state": 4}
    best = DecisionTreeClassifier(**kwargs).fit(X, y).tree_
    assert_same_tree(DecisionTreeClassifier(selector=greedy, **kwargs).fit(X, y).tree_, best)


@pytest.mark.parametrize("greedy", GREEDY_LIMITS, ids=repr)
def test_greedy_limit_grows_the_phase_1_tree_with_ties(greedy):
    # Few distinct values and noisy labels: many tied splits, also between features.
    rng = np.random.default_rng(0)
    X = rng.integers(0, 3, size=(300, 6)).astype(float)
    y = rng.integers(0, 3, size=300)
    best = DecisionTreeClassifier(random_state=2).fit(X, y).tree_
    assert_same_tree(DecisionTreeClassifier(selector=greedy, random_state=2).fit(X, y).tree_, best)


@pytest.mark.parametrize(
    "sel",
    [
        GainWeightedSelector(temperature=1.0),  # spec 02, §6.3: T = 1, no truncation
        GainWeightedSelector(temperature=0.1, top_p=0.9),
        GainWeightedSelector(temperature=1e-3, top_p=0.9, scale="weight"),
        DietterichSelector(),
        MultinomialSelector(),
    ],
    ids=repr,
)
def test_random_selector_trees_are_reproducible_and_random(sel):
    X, y = load_breast_cancer(return_X_y=True)
    a = DecisionTreeClassifier(selector=sel, random_state=1).fit(X, y).tree_
    b = DecisionTreeClassifier(selector=sel, random_state=1).fit(X, y).tree_
    c = DecisionTreeClassifier(selector=sel, random_state=2).fit(X, y).tree_
    assert_same_tree(a, b)
    with pytest.raises(AssertionError):
        assert_same_tree(a, c)


def improvements(tree):
    """Weighted impurity decrease of every internal node, from the fitted arrays."""
    internal = np.flatnonzero(tree.children_left != TREE_LEAF)
    left, right = tree.children_left[internal], tree.children_right[internal]
    w = tree.weighted_n_node_samples
    return (w[internal] / w[0]) * (
        tree.impurity[internal]
        - w[right] / w[internal] * tree.impurity[right]
        - w[left] / w[internal] * tree.impurity[left]
    )


@pytest.mark.parametrize(
    "sel",
    [GainWeightedSelector(temperature=1e6), MultinomialSelector(b1=0.0, b2=0.0)],
    ids=repr,
)
def test_random_selector_only_draws_splits_that_pass_min_impurity_decrease(sel):
    # One informative threshold among many useless ones: nearly uniform sampling would draw
    # a useless split most of the time, and that must not turn the root into a leaf
    # (decision 0012).
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 1))
    y = (X[:, 0] > 0).astype(int)
    flip = rng.random(400) < 0.1
    y[flip] = 1 - y[flip]
    for seed in range(10):
        tree = (
            DecisionTreeClassifier(selector=sel, min_impurity_decrease=0.05, random_state=seed)
            .fit(X, y)
            .tree_
        )
        assert tree.node_count > 1
        assert np.all(improvements(tree) >= 0.05 - 1e-12)


# --- per-node diagnostics (spec 02, §5; decision 0009) -----------------------------------


class CountingSelector:
    """Delegates to ``selector`` and records, per split, the candidates it was offered."""

    def __init__(self, selector):
        self.selector = selector
        self.counts = []

    def validate(self):
        if callable(getattr(self.selector, "validate", None)):
            self.selector.validate()

    def select(self, candidates, rng):
        k = self.selector.select(candidates, rng)
        if k is not None:
            chosen = candidates.feature[k]
            self.counts.append((len(candidates), np.count_nonzero(candidates.feature == chosen)))
        return k


DIAGNOSED = [
    BestSplitSelector(),
    GainWeightedSelector(temperature=0.1),
    DietterichSelector(),
    MultinomialSelector(),
]


def assert_diagnostics_well_formed(tree):
    internal = tree.children_left != TREE_LEAF
    assert np.all(tree.n_candidates[~internal] == TREE_LEAF)
    assert np.all(tree.n_feature_candidates[~internal] == TREE_LEAF)
    assert np.all(tree.n_feature_candidates[internal] >= 1)
    assert np.all(tree.n_feature_candidates[internal] <= tree.n_candidates[internal])
    assert tree.n_candidates.dtype == tree.n_feature_candidates.dtype == np.intp


@pytest.mark.parametrize("selector", DIAGNOSED, ids=repr)
@pytest.mark.parametrize("params", [{}, {"max_features": "sqrt"}], ids=str)
def test_diagnostics_count_the_candidates_of_each_split(selector, params):
    # Without min_impurity_decrease the selector sees every candidate the splitter found.
    X, y = load_breast_cancer(return_X_y=True)
    counting = CountingSelector(selector)
    tree = DecisionTreeClassifier(selector=counting, random_state=0, **params).fit(X, y).tree_
    internal = tree.children_left != TREE_LEAF
    # Preorder: select is called in node-id order, and every split it returns is made.
    expected = np.array(counting.counts).reshape(-1, 2)
    assert len(expected) == np.count_nonzero(internal)
    np.testing.assert_array_equal(tree.n_candidates[internal], expected[:, 0])
    np.testing.assert_array_equal(tree.n_feature_candidates[internal], expected[:, 1])
    assert_diagnostics_well_formed(tree)


@pytest.mark.parametrize("selector", DIAGNOSED, ids=repr)
def test_diagnostics_count_before_the_min_impurity_decrease_filter(selector):
    # Decision 0009 measures the thresholds a feature had in the node, not the ones that
    # survived the filter of decision 0012, so the counts do not depend on that threshold.
    X, y = load_breast_cancer(return_X_y=True)
    counting = CountingSelector(selector)
    clf = DecisionTreeClassifier(selector=counting, min_impurity_decrease=0.005, random_state=0)
    tree = clf.fit(X, y).tree_
    internal = tree.children_left != TREE_LEAF
    offered = np.array(counting.counts).reshape(-1, 2)
    assert len(offered) == np.count_nonzero(internal)
    assert np.all(tree.n_candidates[internal] >= offered[:, 0])
    assert np.all(tree.n_feature_candidates[internal] >= offered[:, 1])
    assert np.any(tree.n_candidates[internal] > offered[:, 0])  # the filter did remove some
    assert_diagnostics_well_formed(tree)


def test_diagnostics_by_hand():
    # Root: feature 0 has three thresholds, feature 1 one; both separate the classes.
    X = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 1.0], [3.0, 1.0]])
    tree = DecisionTreeClassifier(random_state=0).fit(X, [0, 0, 1, 1]).tree_
    assert tree.n_candidates[0] == 4
    assert tree.n_feature_candidates[0] == {0: 3, 1: 1}[tree.feature[0]]
    np.testing.assert_array_equal(tree.n_candidates[1:], [TREE_LEAF, TREE_LEAF])


def test_with_one_feature_both_diagnostics_agree():
    X, y = noisy_data()
    X = X[:, :1]
    tree = DecisionTreeClassifier(selector=MultinomialSelector(), random_state=0).fit(X, y).tree_
    np.testing.assert_array_equal(tree.n_candidates, tree.n_feature_candidates)
    assert tree.node_count > 1

"""The forest against scikit-learn (spec 03, §5.2 and §5.3).

§5.2: each tree of our forest, against a sklearn tree fitted with the same bootstrap
weights, passes layers 1 and 2 of phase 1. §5.3: with T = 0 the forest reproduces
``sklearn.ensemble.RandomForestClassifier`` in distribution, both in prediction and in the
quantities of the mechanism (decision 0016), with paired differences over 30 seeds and a
bound corrected for the number of comparisons (decision 0018). A third control pairs our
tree and sklearn's on the same bootstrap weights, where only tie-breaking differs.
The §5.3 controls take ~20 minutes and are marked ``control``, which the default run
skips: ``uv run pytest -m control``.
Only sklearn's toy datasets are used, never the project's (decision 0015).
"""

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import stats
from sklearn.datasets import load_breast_cancer, load_iris, load_wine, make_classification
from sklearn.ensemble import RandomForestClassifier as SkRandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier as SkDecisionTreeClassifier
from test_equivalence_sklearn import (
    FAST_GRID,
    check_node_by_node,
    grid_params,
    hyperparameters,
    synthetic,
)

from gwtree import DecisionTreeClassifier, GainWeightedSelector, RandomForestClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
from forest_decomposition import check_identities, forest_stats, summarize  # noqa: E402


def forest_bootstraps(seed, n_estimators, n):
    """The bootstrap weights of every tree, rebuilt as in decision 0017."""
    out = []
    for child in np.random.default_rng(seed).spawn(n_estimators):
        out.append(np.bincount(child.integers(0, n, size=n), minlength=n).astype(np.float64))
    return out


# --- §5.2: tree by tree --------------------------------------------------------------


@pytest.mark.parametrize("n_classes", [2, 3])
@pytest.mark.parametrize(
    ("max_depth", "min_samples_split", "min_samples_leaf", "min_impurity_decrease"),
    grid_params(FAST_GRID),
)
def test_layer1_every_tree_is_sklearns_with_one_feature(
    max_depth, min_samples_split, min_samples_leaf, min_impurity_decrease, n_classes
):
    params = hyperparameters(max_depth, min_samples_split, min_samples_leaf, min_impurity_decrease)
    X, y = synthetic(400, 1, n_classes, seed=n_classes)
    X_train, X_test, y_train = X[:300], X[300:], y[:300]
    forest = RandomForestClassifier(n_estimators=10, random_state=4, **params)
    forest.fit(X_train, y_train)
    proba = forest.tree_proba(X_test)
    for t, (tree, w) in enumerate(
        zip(forest.estimators_, forest_bootstraps(4, 10, 300), strict=True)
    ):
        ref = SkDecisionTreeClassifier(random_state=0, **params)
        ref.fit(X_train, y_train, sample_weight=w)
        a, b = tree.tree_, ref.tree_
        assert a.node_count == b.node_count, f"tree {t}"
        for field in ["children_left", "children_right", "feature", "n_node_samples"]:
            np.testing.assert_array_equal(getattr(a, field), getattr(b, field), err_msg=field)
        np.testing.assert_array_equal(a.weighted_n_node_samples, b.weighted_n_node_samples)
        np.testing.assert_allclose(a.threshold, b.threshold, rtol=0, atol=1e-12)
        np.testing.assert_allclose(a.value, b.value[:, 0, :], rtol=0, atol=1e-12)
        np.testing.assert_allclose(proba[t], ref.predict_proba(X_test), rtol=0, atol=1e-12)


@pytest.mark.parametrize(("n", "d", "n_classes"), [(300, 5, 3), (500, 20, 2)])
@pytest.mark.parametrize(
    ("max_depth", "min_samples_split", "min_samples_leaf", "min_impurity_decrease"),
    FAST_GRID,  # the full grid is phase 1's; this checks how the forest calls the tree
)
def test_layer2_every_tree_node_by_node(
    max_depth, min_samples_split, min_samples_leaf, min_impurity_decrease, n, d, n_classes
):
    params = hyperparameters(max_depth, min_samples_split, min_samples_leaf, min_impurity_decrease)
    X, y = synthetic(n, d, n_classes, seed=d)
    forest = RandomForestClassifier(n_estimators=5, max_features=None, random_state=2, **params)
    forest.fit(X, y)
    for tree, w in zip(forest.estimators_, forest_bootstraps(2, 5, n), strict=True):
        check_node_by_node(X, y, w, params, ours=tree)


# --- §5.3: T = 0 reproduces RF in distribution ---------------------------------------


def make_synthetic(seed):
    return make_classification(n_samples=600, n_features=20, n_informative=5, random_state=seed)


DATASETS = {
    "iris": lambda s: load_iris(return_X_y=True),
    "breast_cancer": lambda s: load_breast_cancer(return_X_y=True),
    "wine": lambda s: load_wine(return_X_y=True),
    "synthetic": make_synthetic,
}


# What §5.3 compares; N_COMPARISONS is derived from it so the bound follows any change.
PREDICTION_GRID = {"max_features": ["sqrt", None], "min_samples_leaf": [1, 5]}
PREDICTION_METRICS = ("forest_acc", "forest_brier", "tree_brier", "depth", "leaves")
MECHANISM_DATASETS = ["breast_cancer", "synthetic"]
MECHANISM_METRICS = ("rho", "sigma2", "V_M", "tree_brier")
TREE_DATASETS = ["breast_cancer", "wine"]
TREE_METRICS = ("tree_brier", "leaves")
# Decision 0018: Bonferroni over every comparison, 1 % chance of any false alarm.
N_COMPARISONS = (
    len(DATASETS)
    * len(PREDICTION_GRID["max_features"])
    * len(PREDICTION_GRID["min_samples_leaf"])
    * len(PREDICTION_METRICS)
    + len(MECHANISM_DATASETS) * len(MECHANISM_METRICS)
    + len(TREE_DATASETS) * len(TREE_METRICS)
)
FAMILY_ALPHA = 0.01


def within_bound(diffs, label):
    """|mean| <= t_{1 - alpha/2m, S-1} standard errors of the paired differences.

    Identical differences (zero spread) pass only if they are all zero: a constant
    offset is a deterministic bias, not noise.
    """
    diffs = np.asarray(diffs, dtype=np.float64)
    se = diffs.std(ddof=1) / np.sqrt(len(diffs))
    if se == 0:
        return diffs.mean() == 0, f"{label}: every paired difference is {diffs[0]:.5f}"
    crit = stats.t.ppf(1 - FAMILY_ALPHA / (2 * N_COMPARISONS), len(diffs) - 1)
    return (
        abs(diffs.mean()) <= crit * se,
        f"{label}: mean diff {diffs.mean():.5f}, bound {crit:.2f} SE = {crit * se:.5f}",
    )


def check_all(diffs):
    failures = [msg for ok, msg in (within_bound(v, k) for k, v in diffs.items()) if not ok]
    assert not failures, "; ".join(failures)


def brier(proba, y):
    return float(((proba - np.eye(proba.shape[-1])[y]) ** 2).sum(axis=-1).mean())


def prediction_metrics(tree_proba, depths, leaves, y):
    forest = tree_proba.mean(axis=0)
    return {
        "forest_acc": float((forest.argmax(axis=1) == y).mean()),
        "forest_brier": brier(forest, y),
        "tree_brier": brier(tree_proba, y),
        "depth": float(np.mean(depths)),
        "leaves": float(np.mean(leaves)),
    }


def ours_and_sklearn(params, seed):
    ours = RandomForestClassifier(
        selector=GainWeightedSelector(temperature=0), random_state=seed, **params
    )
    ref = SkRandomForestClassifier(random_state=seed, n_jobs=1, **params)
    return ours, ref


def sklearn_tree_proba(forest, X):
    return np.stack([tree.predict_proba(X) for tree in forest.estimators_])


@pytest.mark.control
@pytest.mark.parametrize("min_samples_leaf", PREDICTION_GRID["min_samples_leaf"])
@pytest.mark.parametrize("max_features", PREDICTION_GRID["max_features"])
@pytest.mark.parametrize("dataset", list(DATASETS))
def test_prediction_matches_sklearn_forest(dataset, max_features, min_samples_leaf):
    params = {
        "n_estimators": 100,
        "max_features": max_features,
        "min_samples_leaf": min_samples_leaf,
    }
    diffs = {}
    for s in range(30):
        X, y = DATASETS[dataset](s)
        _, y = np.unique(y, return_inverse=True)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, stratify=y, random_state=s
        )
        ours, ref = ours_and_sklearn(params, s)
        ours.fit(X_train, y_train)
        ref.fit(X_train, y_train)
        a = prediction_metrics(
            ours.tree_proba(X_test),
            [t.get_depth() for t in ours.estimators_],
            [t.get_n_leaves() for t in ours.estimators_],
            y_test,
        )
        b = prediction_metrics(
            sklearn_tree_proba(ref, X_test),
            [t.get_depth() for t in ref.estimators_],
            [t.get_n_leaves() for t in ref.estimators_],
            y_test,
        )
        assert tuple(a) == PREDICTION_METRICS  # N_COMPARISONS counts these
        for key in a:
            diffs.setdefault(key, []).append(a[key] - b[key])
    check_all(diffs)


def mechanism(fit_tree_proba, X, y, seed, K=10):
    """Decision 0016 in small: test third, K training sets of half the pool, no replacement."""
    X_pool, X_test, y_pool, y_test = train_test_split(
        X, y, test_size=1 / 3, stratify=y, random_state=seed
    )
    m = len(y_pool) // 2
    per_forest = []
    for k in range(K):
        rows = np.random.default_rng(seed * 100 + k).permutation(len(y_pool))[:m]
        proba = fit_tree_proba(X_pool[rows], y_pool[rows], X_test, 1000 + seed * 100 + k)
        per_forest.append(forest_stats(proba, y_test))
    row = summarize(per_forest, y_test)
    check_identities(row)
    return row


def ours_tree_proba(X_train, y_train, X_test, seed):
    forest = RandomForestClassifier(
        n_estimators=50, selector=GainWeightedSelector(temperature=0), random_state=seed
    )
    return forest.fit(X_train, y_train).tree_proba(X_test)


def sklearn_forest_tree_proba(X_train, y_train, X_test, seed):
    forest = SkRandomForestClassifier(n_estimators=50, random_state=seed, n_jobs=1)
    return sklearn_tree_proba(forest.fit(X_train, y_train), X_test)


@pytest.mark.control
@pytest.mark.parametrize("dataset", MECHANISM_DATASETS)
def test_mechanism_matches_sklearn_forest(dataset):
    diffs = {}
    for s in range(30):
        X, y = DATASETS[dataset](s)
        _, y = np.unique(y, return_inverse=True)
        a = mechanism(ours_tree_proba, X, y, s)
        b = mechanism(sklearn_forest_tree_proba, X, y, s)
        for key in MECHANISM_METRICS:
            diffs.setdefault(key, []).append(a[key] - b[key])
    check_all(diffs)


def tree_by_tree(X, y, n_splits=200, n_trees=20):
    """Paired differences of test Brier and leaves, same weights, max_features=None.

    The trees of one split share its partition, so their differences are not independent:
    each split contributes the mean of its ``n_trees`` differences.
    """
    d_brier, d_leaves = [], []
    for s in range(n_splits):
        split_brier, split_leaves = [], []
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, stratify=y, random_state=s
        )
        for t in range(n_trees):
            g = np.random.default_rng([s, t])
            n = len(y_train)
            w = np.bincount(g.integers(0, n, n), minlength=n).astype(np.float64)
            ours = DecisionTreeClassifier(random_state=g).fit(X_train, y_train, sample_weight=w)
            ref = SkDecisionTreeClassifier(random_state=s * 100 + t)
            ref.fit(X_train, y_train, sample_weight=w)
            split_brier.append(
                brier(ours.predict_proba(X_test), y_test) - brier(ref.predict_proba(X_test), y_test)
            )
            split_leaves.append(ours.get_n_leaves() - ref.get_n_leaves())
        d_brier.append(np.mean(split_brier))
        d_leaves.append(np.mean(split_leaves))
    return {"tree_brier": d_brier, "leaves": d_leaves}


@pytest.mark.control
@pytest.mark.parametrize("dataset", TREE_DATASETS)
def test_tree_by_tree_matches_sklearn_with_the_same_weights(dataset):
    # Grown trees with every feature: they differ from sklearn's only where splits tie.
    X, y = DATASETS[dataset](0)
    _, y = np.unique(y, return_inverse=True)
    diffs = tree_by_tree(X, y)
    check_all(diffs)

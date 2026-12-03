"""Unit tests of the forest (spec 03, §5.1)."""

import copy as copy_module
import dataclasses

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.datasets import load_breast_cancer, load_iris, make_classification
from sklearn.exceptions import NotFittedError
from sklearn.model_selection import cross_val_score

from gwtree import (
    BestSplitSelector,
    DecisionTreeClassifier,
    DietterichSelector,
    GainWeightedSelector,
    MultinomialSelector,
    RandomForestClassifier,
)

TREE_ARRAYS = [f.name for f in dataclasses.fields(DecisionTreeClassifier().fit([[0]], [0]).tree_)]


def assert_same_tree(a, b):
    for name in TREE_ARRAYS:
        np.testing.assert_array_equal(getattr(a.tree_, name), getattr(b.tree_, name), name)


def assert_same_forest(a, b):
    assert len(a.estimators_) == len(b.estimators_)
    for ta, tb in zip(a.estimators_, b.estimators_, strict=True):
        assert_same_tree(ta, tb)


def bootstrap_of(seed, n_estimators, t, n):
    child = np.random.default_rng(seed).spawn(n_estimators)[t]
    return np.bincount(child.integers(0, n, size=n), minlength=n).astype(np.float64)


def data(n=200, d=8, seed=0):
    return make_classification(
        n_samples=n, n_features=d, n_informative=4, n_classes=3, random_state=seed
    )


def leaf_rows(tree, X, w):
    """Distinct rows with positive weight in each leaf."""
    leaves = tree.apply(X[w > 0])
    return np.bincount(leaves, minlength=tree.tree_.node_count)[tree.tree_.children_left == -1]


# --- Bootstrap as weights ------------------------------------------------------------


def assert_trees_are_their_bootstraps(forest, X, y, seed, **tree_params):
    """Each tree equals one fitted by hand with its bootstrap and its child after the draw."""
    n, n_estimators = len(y), len(forest.estimators_)
    for t, tree in enumerate(forest.estimators_):
        w = bootstrap_of(seed, n_estimators, t, n)
        assert tree.tree_.weighted_n_node_samples[0] == n
        assert tree.tree_.n_node_samples[0] == np.count_nonzero(w)
        child = np.random.default_rng(seed).spawn(n_estimators)[t]
        child.integers(0, n, size=n)
        by_hand = DecisionTreeClassifier(random_state=child, **tree_params)
        assert_same_tree(tree, by_hand.fit(X, y, sample_weight=w))


def test_each_tree_gets_its_bootstrap_as_weights():
    X, y = data()
    forest = RandomForestClassifier(n_estimators=5, max_features=3, random_state=7).fit(X, y)
    assert_trees_are_their_bootstraps(forest, X, y, 7, max_features=3)


def test_min_samples_leaf_counts_distinct_rows():
    X, y = data(n=300)
    forest = RandomForestClassifier(n_estimators=5, min_samples_leaf=5, random_state=0)
    forest.fit(X, y)
    for t, tree in enumerate(forest.estimators_):
        assert leaf_rows(tree, X.astype(np.float32), bootstrap_of(0, 5, t, len(y))).min() >= 5


def test_without_bootstrap_every_row_has_weight_one():
    X, y = data()
    forest = RandomForestClassifier(n_estimators=3, bootstrap=False, random_state=0).fit(X, y)
    for tree in forest.estimators_:
        assert tree.tree_.weighted_n_node_samples[0] == len(y)
        assert tree.tree_.n_node_samples[0] == len(y)


def test_without_bootstrap_or_feature_sampling_one_feature_gives_identical_trees():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(150, 1))
    y = (X[:, 0] + rng.normal(scale=0.5, size=150) > 0).astype(int)
    forest = RandomForestClassifier(
        n_estimators=4, bootstrap=False, max_features=None, random_state=0
    ).fit(X, y)
    for tree in forest.estimators_[1:]:
        assert_same_tree(tree, forest.estimators_[0])


# --- Seeds (decision 0017) -----------------------------------------------------------


@pytest.mark.parametrize(
    ("selector", "max_features"),
    [
        (GainWeightedSelector(temperature=0.1), "sqrt"),
        (MultinomialSelector(), "sqrt"),
        (DietterichSelector(k=5), None),
        (BestSplitSelector(), 2),
    ],
)
def test_same_seed_gives_the_same_bootstraps_whatever_the_method(selector, max_features):
    # Every forest's trees are their bootstraps rebuilt from the seed alone, so all
    # methods share them row by row.
    X, y = data()
    params = {"max_features": max_features, "selector": selector}
    forest = RandomForestClassifier(n_estimators=6, random_state=3, **params).fit(X, y)
    assert_trees_are_their_bootstraps(forest, X, y, 3, **params)


def test_first_trees_do_not_depend_on_n_estimators():
    X, y = data()
    small = RandomForestClassifier(n_estimators=10, random_state=1).fit(X, y)
    large = RandomForestClassifier(n_estimators=30, random_state=1).fit(X, y)
    for a, b in zip(small.estimators_, large.estimators_[:10], strict=True):
        assert_same_tree(a, b)


@pytest.mark.parametrize("selector", [None, GainWeightedSelector(1.0), MultinomialSelector()])
def test_integer_seed_refits_bit_identically(selector):
    X, y = data()
    forest = RandomForestClassifier(n_estimators=8, selector=selector, random_state=5)
    first = forest.fit(X, y).tree_proba(X)
    second = forest.fit(X, y).tree_proba(X)
    np.testing.assert_array_equal(first, second)


def test_generator_seed_advances_between_fits_and_copies_reproduce():
    X, y = data()
    rng = np.random.default_rng(0)
    copy = copy_module.deepcopy(rng)
    forest = RandomForestClassifier(n_estimators=4, random_state=rng)
    first = forest.fit(X, y).tree_proba(X)
    second = forest.fit(X, y).tree_proba(X)
    assert not np.array_equal(first, second)
    again = RandomForestClassifier(n_estimators=4, random_state=copy).fit(X, y).tree_proba(X)
    np.testing.assert_array_equal(first, again)


def test_different_seeds_give_different_forests():
    X, y = data()
    a = RandomForestClassifier(n_estimators=4, random_state=0).fit(X, y).tree_proba(X)
    b = RandomForestClassifier(n_estimators=4, random_state=1).fit(X, y).tree_proba(X)
    assert not np.array_equal(a, b)


# --- Exact greedy limit --------------------------------------------------------------


@pytest.mark.parametrize("greedy", [GainWeightedSelector(temperature=0), DietterichSelector(k=1)])
@pytest.mark.parametrize("max_features", [None, "sqrt"])
def test_greedy_limit_is_the_best_split_forest(greedy, max_features):
    X, y = load_breast_cancer(return_X_y=True)
    kwargs = {"n_estimators": 5, "max_features": max_features, "random_state": 11}
    best = RandomForestClassifier(selector=BestSplitSelector(), **kwargs).fit(X, y)
    assert_same_forest(RandomForestClassifier(selector=greedy, **kwargs).fit(X, y), best)


# --- Outputs -------------------------------------------------------------------------


def test_tree_proba_shape_and_forest_average():
    X, y = load_iris(return_X_y=True)
    forest = RandomForestClassifier(n_estimators=7, random_state=0).fit(X, y)
    proba = forest.tree_proba(X[:20])
    assert proba.shape == (7, 20, 3)
    assert proba.dtype == np.float64
    np.testing.assert_allclose(proba.sum(axis=2), 1.0)
    np.testing.assert_allclose(forest.predict_proba(X[:20]), proba.mean(axis=0), atol=1e-15)
    for t, tree in enumerate(forest.estimators_):
        np.testing.assert_array_equal(proba[t], tree.predict_proba(X[:20]))


def test_predict_returns_original_labels():
    X, y = load_iris(return_X_y=True)
    names = np.array(["setosa", "versicolor", "virginica"])[y]
    forest = RandomForestClassifier(n_estimators=10, random_state=0).fit(X, names)
    np.testing.assert_array_equal(forest.classes_, ["setosa", "versicolor", "virginica"])
    predicted = forest.predict(X)
    expected = forest.classes_[forest.predict_proba(X).argmax(axis=1)]
    np.testing.assert_array_equal(predicted, expected)
    assert (predicted == names).mean() > 0.95


def test_predict_ties_go_to_the_first_class():
    X = np.zeros((4, 1))
    y = np.array([5, 5, 2, 2])
    forest = RandomForestClassifier(n_estimators=3, bootstrap=False, random_state=0).fit(X, y)
    np.testing.assert_array_equal(forest.predict(X), [2, 2, 2, 2])


def test_tie_between_trees_goes_to_the_first_class():
    X = np.array([[0.0], [1.0]])
    forest = RandomForestClassifier(n_estimators=2, random_state=0).fit(X, ["b", "a"])
    # Replace the trees by two that disagree on x = 0: [1, 0] and [0, 1].
    one = DecisionTreeClassifier().fit(X, [0, 1])
    other = DecisionTreeClassifier().fit(X, [1, 0])
    forest.estimators_ = [one, other]
    np.testing.assert_array_equal(forest.predict_proba([[0.0]]), [[0.5, 0.5]])
    np.testing.assert_array_equal(forest.predict([[0.0]]), ["a"])


def test_failed_fit_leaves_the_forest_unfitted():
    X, y = load_iris(return_X_y=True)
    forest = RandomForestClassifier(n_estimators=2, random_state=0).fit(X, y)
    with pytest.raises(ValueError):
        forest.set_params(max_features=10).fit(X, y)  # only 4 features
    with pytest.raises(NotFittedError):
        forest.predict(X)


def test_class_missing_from_a_bootstrap_is_a_zero_column():
    # One row of class 2 among many: some bootstraps miss it.
    X = np.arange(41, dtype=float).reshape(-1, 1)
    y = np.array([0] * 20 + [1] * 20 + [2])
    forest = RandomForestClassifier(n_estimators=20, random_state=0).fit(X, y)
    missing = [t for t in range(20) if bootstrap_of(0, 20, t, len(y))[-1] == 0]
    assert missing, "with these seeds some bootstrap should miss the last row"
    proba = forest.tree_proba(X)
    for t in missing:
        assert forest.estimators_[t].n_classes_ == 3
        assert np.all(proba[t, :, 2] == 0)


# --- Scikit-learn API ----------------------------------------------------------------


def test_init_only_stores_parameters():
    forest = RandomForestClassifier(n_estimators=-1, selector="anything")
    assert forest.n_estimators == -1
    assert forest.selector == "anything"


def test_get_set_params_and_clone():
    forest = RandomForestClassifier(n_estimators=3, selector=GainWeightedSelector(0.1))
    forest.set_params(min_samples_leaf=2)
    assert forest.get_params()["min_samples_leaf"] == 2
    copy = clone(forest.fit(*load_iris(return_X_y=True)))
    assert copy.get_params()["n_estimators"] == 3
    assert isinstance(copy.selector, GainWeightedSelector)
    assert not hasattr(copy, "estimators_")


def test_cross_val_score_runs():
    X, y = load_iris(return_X_y=True)
    forest = RandomForestClassifier(n_estimators=10, random_state=0)
    scores = cross_val_score(forest, X, y, cv=3)
    assert scores.shape == (3,)
    assert scores.mean() > 0.85


def test_dataframe_input_stores_feature_names():
    X, y = load_iris(return_X_y=True, as_frame=True)
    forest = RandomForestClassifier(n_estimators=2, random_state=0).fit(X, y)
    np.testing.assert_array_equal(forest.feature_names_in_, X.columns)
    assert forest.n_features_in_ == 4
    assert isinstance(X, pd.DataFrame)
    forest.predict(X)


def test_predict_before_fit_raises_not_fitted():
    with pytest.raises(NotFittedError):
        RandomForestClassifier().predict(np.zeros((2, 2)))


def test_wrong_number_of_columns_raises_value_error():
    X, y = load_iris(return_X_y=True)
    forest = RandomForestClassifier(n_estimators=2, random_state=0).fit(X, y)
    with pytest.raises(ValueError):
        forest.tree_proba(X[:, :3])


@pytest.mark.parametrize(
    "params",
    [
        {"n_estimators": 0},
        {"n_estimators": 2.5},
        {"bootstrap": "yes"},
        {"max_depth": 0},
        {"min_samples_leaf": 0},
        {"max_features": "all"},
        {"random_state": -1},
        {"selector": object()},
    ],
)
def test_invalid_parameters_raise_on_fit(params):
    X, y = load_iris(return_X_y=True)
    with pytest.raises(ValueError):
        RandomForestClassifier(**params).fit(X, y)


@pytest.mark.parametrize(
    "selector",
    [GainWeightedSelector(temperature=-1), DietterichSelector(k=0), MultinomialSelector(b1=-1)],
)
def test_invalid_selector_raises_even_if_trees_are_stumps(selector):
    X = np.zeros((5, 2))
    y = np.zeros(5, dtype=int)  # every tree is a single leaf
    with pytest.raises(ValueError):
        RandomForestClassifier(n_estimators=2, selector=selector).fit(X, y)

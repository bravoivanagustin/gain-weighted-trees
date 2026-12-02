"""Tests for the scikit-learn API of the classifier (spec 01, §2, §5.7 and §7.3)."""

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.datasets import load_iris
from sklearn.exceptions import NotFittedError
from sklearn.model_selection import cross_val_score

from gwtree import (
    BestSplitSelector,
    DecisionTreeClassifier,
    DietterichSelector,
    GainWeightedSelector,
    MultinomialSelector,
)


def test_init_only_stores_parameters():
    clf = DecisionTreeClassifier(max_depth=-5, selector="anything")
    assert clf.max_depth == -5
    assert clf.selector == "anything"


def test_get_and_set_params():
    clf = DecisionTreeClassifier(max_depth=3)
    params = clf.get_params()
    assert params["max_depth"] == 3
    assert params["selector"] is None
    clf.set_params(min_samples_leaf=4)
    assert clf.min_samples_leaf == 4


def test_clone_keeps_parameters_and_drops_fit():
    X, y = load_iris(return_X_y=True)
    clf = DecisionTreeClassifier(max_depth=2, selector=BestSplitSelector()).fit(X, y)
    copy = clone(clf)
    assert copy.get_params()["max_depth"] == 2
    assert isinstance(copy.selector, BestSplitSelector)
    assert not hasattr(copy, "tree_")


def test_cross_val_score_runs():
    X, y = load_iris(return_X_y=True)
    scores = cross_val_score(DecisionTreeClassifier(random_state=0), X, y, cv=3)
    assert scores.shape == (3,)
    assert scores.mean() > 0.85


def test_string_labels_are_returned_as_is():
    X = np.array([[0.0], [1.0], [2.0], [3.0]])
    y = np.array(["cat", "dog", "dog", "cat"])
    clf = DecisionTreeClassifier().fit(X, y)
    np.testing.assert_array_equal(clf.classes_, ["cat", "dog"])
    np.testing.assert_array_equal(clf.predict(X), y)


def test_non_contiguous_integer_labels_are_returned_as_is():
    X = np.array([[0.0], [1.0], [2.0], [3.0]])
    y = np.array([3, 7, 7, 3])
    clf = DecisionTreeClassifier().fit(X, y)
    np.testing.assert_array_equal(clf.classes_, [3, 7])
    assert clf.n_classes_ == 2
    np.testing.assert_array_equal(clf.predict(X), y)


def test_predict_before_fit_raises_not_fitted():
    clf = DecisionTreeClassifier()
    for method in (clf.predict, clf.predict_proba, clf.apply):
        with pytest.raises(NotFittedError):
            method([[0.0]])


def test_wrong_number_of_columns_raises_value_error():
    X, y = load_iris(return_X_y=True)
    clf = DecisionTreeClassifier().fit(X, y)
    for method in (clf.predict, clf.predict_proba, clf.apply):
        with pytest.raises(ValueError):
            method(X[:, :3])


def test_dataframe_input_stores_feature_names():
    X, y = load_iris(return_X_y=True, as_frame=True)
    clf = DecisionTreeClassifier().fit(X, y)
    np.testing.assert_array_equal(clf.feature_names_in_, X.columns)
    assert clf.n_features_in_ == 4


def test_numpy_input_has_no_feature_names():
    X, y = load_iris(return_X_y=True)
    clf = DecisionTreeClassifier().fit(X, y)
    assert not hasattr(clf, "feature_names_in_")
    assert clf.n_features_in_ == 4


def test_predict_proba_rows_sum_to_one_and_match_predict():
    X, y = load_iris(return_X_y=True)
    clf = DecisionTreeClassifier(max_depth=2, random_state=0).fit(X, y)
    proba = clf.predict_proba(X)
    assert proba.shape == (len(X), 3)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)
    np.testing.assert_array_equal(clf.predict(X), clf.classes_[proba.argmax(axis=1)])


def test_predict_ties_go_to_the_first_class():
    X = np.array([[0.0], [0.0]])
    clf = DecisionTreeClassifier().fit(X, ["b", "a"])
    np.testing.assert_array_equal(clf.predict_proba([[0.0]]), [[0.5, 0.5]])
    assert clf.predict([[0.0]])[0] == "a"


def test_apply_returns_leaf_ids():
    X, y = load_iris(return_X_y=True)
    clf = DecisionTreeClassifier(max_depth=3, random_state=0).fit(X, y)
    leaves = clf.apply(X)
    assert leaves.dtype == np.intp
    assert np.all(clf.tree_.children_left[leaves] == -1)
    assert len(np.unique(leaves)) <= clf.get_n_leaves()


def test_apply_follows_the_split_convention():
    # x <= threshold goes left: a value equal to the threshold stays on the left.
    X = np.array([[0.0], [2.0]])
    clf = DecisionTreeClassifier().fit(X, [0, 1])
    threshold = clf.tree_.threshold[0]
    assert threshold == 1.0
    just_above = np.nextafter(np.float32(1.0), np.float32(2.0))  # X is compared in float32
    np.testing.assert_array_equal(clf.apply([[1.0], [just_above]]), [1, 2])


def test_get_depth_and_get_n_leaves():
    X, y = load_iris(return_X_y=True)
    clf = DecisionTreeClassifier(max_depth=2, random_state=0).fit(X, y)
    assert clf.get_depth() == clf.tree_.max_depth == 2
    assert clf.get_n_leaves() == np.sum(clf.tree_.children_left == -1)


def test_score_comes_from_classifier_mixin():
    X, y = load_iris(return_X_y=True)
    assert DecisionTreeClassifier(random_state=0).fit(X, y).score(X, y) == 1.0


def test_custom_selector_is_used():
    class LastCandidate:
        def select(self, candidates, rng):
            return len(candidates) - 1 if len(candidates) else None

    X = np.arange(6.0)[:, None]
    y = [0, 1, 0, 1, 0, 1]
    clf = DecisionTreeClassifier(max_depth=1, selector=LastCandidate()).fit(X, y)
    assert clf.tree_.threshold[0] == 4.5


def test_selector_returning_none_makes_a_leaf():
    class NeverSplit:
        def select(self, candidates, rng):
            return None

    X, y = load_iris(return_X_y=True)
    assert DecisionTreeClassifier(selector=NeverSplit()).fit(X, y).tree_.node_count == 1


@pytest.mark.parametrize("bad", [-1, 99, 1.0, True, "0"])
def test_selector_returning_an_invalid_index_raises(bad):
    class BadSelector:
        def select(self, candidates, rng):
            return bad

    X, y = load_iris(return_X_y=True)
    with pytest.raises(ValueError, match="select returned"):
        DecisionTreeClassifier(selector=BadSelector()).fit(X, y)


def test_numpy_integer_index_is_accepted():
    class NumpyIndex:
        def select(self, candidates, rng):
            return np.intp(0) if len(candidates) else None

    X, y = load_iris(return_X_y=True)
    DecisionTreeClassifier(max_depth=2, selector=NumpyIndex()).fit(X, y)


def test_integer_seed_refits_identically_generator_advances():
    X, y = load_iris(return_X_y=True)
    seeded = DecisionTreeClassifier(max_features=1, random_state=4)
    a = seeded.fit(X, y).tree_.threshold.copy()
    np.testing.assert_array_equal(seeded.fit(X, y).tree_.threshold, a)
    # A Generator is used as given, like a RandomState in sklearn: each fit advances it.
    gen = np.random.default_rng(4)
    before = gen.bit_generator.state
    DecisionTreeClassifier(max_features=1, random_state=gen).fit(X, y)
    assert gen.bit_generator.state != before


# --- phase 2 selectors through the estimator API (spec 02, §6.3) --------------------------


@pytest.mark.parametrize(
    "selector",
    [GainWeightedSelector(temperature=0.1), DietterichSelector(), MultinomialSelector()],
    ids=repr,
)
def test_phase_2_selectors_work_with_clone_and_cross_validation(selector):
    X, y = load_iris(return_X_y=True)
    clf = DecisionTreeClassifier(selector=selector, random_state=0)
    copy = clone(clf)
    assert repr(copy.selector) == repr(clf.selector)
    scores = cross_val_score(clf, X, y, cv=3)
    assert scores.shape == (3,)


@pytest.mark.parametrize(
    ("selector", "name"),
    [
        (GainWeightedSelector(temperature=-1.0), "temperature"),
        (DietterichSelector(k=0), "k"),
        (MultinomialSelector(b1=-1.0), "b1"),
    ],
)
def test_invalid_selector_parameters_raise_on_fit(selector, name):
    X, y = load_iris(return_X_y=True)
    with pytest.raises(ValueError, match=name):
        DecisionTreeClassifier(selector=selector).fit(X, y)

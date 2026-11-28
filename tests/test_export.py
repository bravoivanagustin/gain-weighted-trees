"""Tests for feature_importances_ and export_text (spec 01, §2, §5.6 and §9 M4)."""

import numpy as np
import pytest
from sklearn.datasets import load_iris
from sklearn.exceptions import NotFittedError
from sklearn.tree import DecisionTreeClassifier as SkDecisionTreeClassifier
from sklearn.tree import export_text as sk_export_text

from gwtree import DecisionTreeClassifier, export_text


def one_feature_data(n=300, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 1))
    y = (np.sin(3 * X[:, 0]) > 0).astype(int) + (X[:, 0] > 1)
    flip = rng.random(n) < 0.15
    y[flip] = rng.integers(0, 3, flip.sum())
    return X, y


# --- feature_importances_ ----------------------------------------------------------------


def test_importances_sum_to_one_and_are_non_negative():
    X, y = load_iris(return_X_y=True)
    imp = DecisionTreeClassifier(random_state=0).fit(X, y).feature_importances_
    assert imp.shape == (4,)
    assert np.all(imp >= 0)
    assert imp.sum() == pytest.approx(1.0)


def test_unused_features_have_zero_importance():
    X, y = load_iris(return_X_y=True)
    clf = DecisionTreeClassifier(max_depth=1, random_state=0).fit(X, y)
    used = clf.tree_.feature[0]
    expected = np.zeros(4)
    expected[used] = 1.0
    np.testing.assert_array_equal(clf.feature_importances_, expected)


def test_importances_are_zero_when_the_root_is_a_leaf():
    clf = DecisionTreeClassifier().fit(np.arange(5.0)[:, None], np.zeros(5))
    np.testing.assert_array_equal(clf.feature_importances_, [0.0])


def test_importances_match_definition():
    # imp[f] = sum over internal nodes split on f of W_t*G_t - W_L*G_L - W_R*G_R,
    # divided by W_root and normalized (spec §5.6).
    X, y = load_iris(return_X_y=True)
    w = np.bincount(np.random.default_rng(0).integers(0, len(y), len(y)), minlength=len(y))
    clf = DecisionTreeClassifier(max_depth=4, random_state=0).fit(X, y, sample_weight=w)
    t = clf.tree_
    expected = np.zeros(4)
    for node in np.flatnonzero(t.children_left != -1):
        left, right = t.children_left[node], t.children_right[node]
        wn, g = t.weighted_n_node_samples, t.impurity
        expected[t.feature[node]] += wn[node] * g[node] - wn[left] * g[left] - wn[right] * g[right]
    expected /= t.weighted_n_node_samples[0]
    expected /= expected.sum()
    np.testing.assert_allclose(clf.feature_importances_, expected, rtol=0, atol=1e-12)


def test_importances_match_sklearn_with_one_feature():
    # Layer 1 compares them on the whole grid; this is the quick check.
    X, y = one_feature_data()
    ours = DecisionTreeClassifier(max_depth=4).fit(X, y)
    ref = SkDecisionTreeClassifier(max_depth=4, random_state=0).fit(X, y)
    # Not bit for bit: sklearn's compiled code may fuse multiply-adds on some platforms.
    np.testing.assert_allclose(ours.feature_importances_, ref.feature_importances_, atol=1e-12)


def test_importances_before_fit_raise_not_fitted():
    with pytest.raises(NotFittedError):
        _ = DecisionTreeClassifier().feature_importances_


# --- export_text -------------------------------------------------------------------------


@pytest.mark.parametrize("decimals", [0, 2, 5])
@pytest.mark.parametrize("max_depth", [1, 3, None])
def test_export_text_matches_sklearn_with_one_feature(max_depth, decimals):
    X, y = one_feature_data()
    labels = np.array(["low", "mid", "high"])[y]
    ours = DecisionTreeClassifier(max_depth=max_depth).fit(X, labels)
    ref = SkDecisionTreeClassifier(max_depth=max_depth, random_state=0).fit(X, labels)
    # sklearn truncates below depth 10 by default; ours prints the whole tree.
    expected = sk_export_text(ref, decimals=decimals, max_depth=1000)
    assert export_text(ours, decimals=decimals) == expected


def test_export_text_feature_names():
    X, y = one_feature_data()
    ours = DecisionTreeClassifier(max_depth=2).fit(X, y)
    ref = SkDecisionTreeClassifier(max_depth=2, random_state=0).fit(X, y)
    assert export_text(ours, feature_names=["x"]) == sk_export_text(ref, feature_names=["x"])
    assert export_text(ours, feature_names=["x"]).startswith("|--- x <= ")


def test_export_text_layout():
    X = np.array([[0.0], [1.0], [2.0], [3.0]])
    clf = DecisionTreeClassifier().fit(X, ["a", "a", "b", "c"])
    assert export_text(clf) == (
        "|--- feature_0 <= 1.50\n"
        "|   |--- class: a\n"
        "|--- feature_0 >  1.50\n"
        "|   |--- feature_0 <= 2.50\n"
        "|   |   |--- class: b\n"
        "|   |--- feature_0 >  2.50\n"
        "|   |   |--- class: c\n"
    )


def test_export_text_single_class_prints_the_label():
    # sklearn prints the class index (0) here; we print the label.
    clf = DecisionTreeClassifier().fit([[0.0], [1.0]], ["only", "only"])
    assert export_text(clf) == "|--- class: only\n"


def test_export_text_wrong_number_of_feature_names():
    X, y = load_iris(return_X_y=True)
    clf = DecisionTreeClassifier(max_depth=1).fit(X, y)
    with pytest.raises(ValueError, match="feature_names"):
        export_text(clf, feature_names=["a", "b"])


def test_export_text_before_fit_raises_not_fitted():
    with pytest.raises(NotFittedError):
        export_text(DecisionTreeClassifier())


def test_unnormalized_importances_like_sklearn():
    X, y = one_feature_data()
    ours = DecisionTreeClassifier(max_depth=3).fit(X, y)
    ref = SkDecisionTreeClassifier(max_depth=3, random_state=0).fit(X, y)
    np.testing.assert_allclose(
        ours.tree_.compute_feature_importances(normalize=False),
        ref.tree_.compute_feature_importances(normalize=False),
        atol=1e-12,
    )


@pytest.mark.parametrize("decimals", [-1, None, 1.5, True])
def test_export_text_invalid_decimals(decimals):
    clf = DecisionTreeClassifier().fit([[0.0], [1.0]], [0, 0])
    with pytest.raises(ValueError, match="decimals"):
        export_text(clf, decimals=decimals)


def test_export_text_accepts_any_sequence_of_names():
    X, y = one_feature_data()
    clf = DecisionTreeClassifier(max_depth=1).fit(X, y)
    assert export_text(clf, feature_names=iter(["x"])) == export_text(clf, feature_names=["x"])
    assert export_text(clf, feature_names=np.array(["x"])) == export_text(clf, feature_names=("x",))

"""Tests for the Gini impurity (spec 01, §5.1 and §7.1)."""

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays
from sklearn.tree import DecisionTreeClassifier as SkDecisionTreeClassifier

from gwtree._criterion import gini


def gini_textbook(wcounts):
    """Sum of p(1 - p): mathematically equal to gini, but rounds differently."""
    p = wcounts / wcounts.sum(axis=-1, keepdims=True)
    return (p * (1.0 - p)).sum(axis=-1)


def gini_sklearn_loop(counts):
    """Scalar port of sklearn's ``Gini.node_impurity``, in its order of operations."""
    sq_count = 0.0
    weighted_n = 0.0
    for count_k in counts:
        sq_count += float(count_k) * float(count_k)
        weighted_n += float(count_k)
    return 1.0 - sq_count / (weighted_n * weighted_n)


# Integer weighted counts with at least one positive entry, as produced by integer weights.
positive_counts = arrays(
    np.float64,
    st.integers(min_value=1, max_value=8),
    elements=st.integers(min_value=0, max_value=10_000).map(float),
).filter(lambda c: c.sum() > 0)


def test_pure_node_is_zero():
    assert gini(np.array([7.0, 0.0, 0.0])) == 0.0


def test_two_balanced_classes_is_half():
    assert gini(np.array([5.0, 5.0])) == 0.5


@pytest.mark.parametrize("n_classes", [2, 3, 5, 10])
def test_uniform_classes(n_classes):
    assert gini(np.full(n_classes, 4.0)) == pytest.approx(1.0 - 1.0 / n_classes, abs=1e-15)


def test_returns_float64_scalar_shape_for_1d_input():
    result = gini(np.array([3, 1]))
    assert result.shape == ()
    assert result.dtype == np.float64


def test_batch_over_leading_axes():
    wcounts = np.array(
        [
            [[1.0, 0.0], [1.0, 1.0]],
            [[3.0, 1.0], [0.0, 2.0]],
        ]
    )
    result = gini(wcounts)
    assert result.shape == (2, 2)
    expected = np.array([[gini_sklearn_loop(c) for c in row] for row in wcounts])
    np.testing.assert_array_equal(result, expected)


def test_weighted_counts():
    # Weights 3 and 1 for one sample of each class are the same as counts [3, 1].
    assert gini(np.array([3.0, 1.0])) == 1.0 - (9.0 + 1.0) / 16.0


@given(positive_counts)
def test_close_to_textbook_formula(counts):
    np.testing.assert_allclose(gini(counts), gini_textbook(counts), rtol=0, atol=1e-15)


@given(positive_counts)
def test_bit_identical_to_sklearn_order_of_operations(counts):
    assert gini(counts) == gini_sklearn_loop(counts)


@given(positive_counts)
def test_bit_identical_to_sklearn_root_impurity(counts):
    # One sample per class carrying the class count as its weight: the root of a sklearn
    # tree then has exactly these weighted counts, and its impurity is sklearn's Gini.
    present = np.flatnonzero(counts)
    X = np.zeros((present.size, 1), dtype=np.float32)
    clf = SkDecisionTreeClassifier(max_depth=1, random_state=0)
    clf.fit(X, present, sample_weight=counts[present])
    assert gini(counts) == clf.tree_.impurity[0]

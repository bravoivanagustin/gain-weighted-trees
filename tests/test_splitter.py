"""Tests for the candidate-split table (spec 01, §4.1, §5.2, §5.5 and §7.1)."""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from sklearn.tree import DecisionTreeClassifier as SkDecisionTreeClassifier

from gwtree._criterion import gini
from gwtree._splitter import FEATURE_THRESHOLD, CandidateSplits, node_candidate_splits

EPSILON = np.finfo(np.float64).eps


def split_node(X, y, w=None, *, min_samples_leaf=1, max_features=None, seed=0, n_classes=None):
    X = np.ascontiguousarray(X, dtype=np.float32)
    if X.ndim == 1:
        X = X[:, None]
    y = np.asarray(y, dtype=np.intp)
    w = np.ones(len(y)) if w is None else np.asarray(w, dtype=np.float64)
    idx = np.flatnonzero(w > 0)
    return node_candidate_splits(
        X,
        y,
        w,
        idx,
        n_classes=int(y.max()) + 1 if n_classes is None else n_classes,
        max_features=X.shape[1] if max_features is None else max_features,
        min_samples_leaf=min_samples_leaf,
        rng=np.random.default_rng(seed),
    )


def brute_force(x, y, w, n_classes, min_samples_leaf):
    """Every '<=' split between distinct values, with Gini recomputed from scratch.

    Only valid when distinct values are more than FEATURE_THRESHOLD apart.
    """
    values = np.unique(x)
    out = []
    for lo, hi in zip(values[:-1], values[1:], strict=True):
        left = x <= lo
        if left.sum() < min_samples_leaf or (~left).sum() < min_samples_leaf:
            continue
        cl = [sum(w[i] for i in range(len(y)) if left[i] and y[i] == k) for k in range(n_classes)]
        cr = [
            sum(w[i] for i in range(len(y)) if not left[i] and y[i] == k) for k in range(n_classes)
        ]
        wl, wr = sum(cl), sum(cr)
        g_l = 1 - sum(c * c for c in cl) / wl**2
        g_r = 1 - sum(c * c for c in cr) / wr**2
        g_t = 1 - sum((a + b) ** 2 for a, b in zip(cl, cr, strict=True)) / (wl + wr) ** 2
        thr = float(lo) / 2.0 + float(hi) / 2.0
        if thr == float(hi):
            thr = float(lo)
        out.append((thr, g_t - (wl * g_l + wr * g_r) / (wl + wr), int(left.sum()), wl))
    return out


@st.composite
def separated_feature_data(draw, max_n=30):
    n = draw(st.integers(min_value=2, max_value=max_n))
    n_classes = draw(st.integers(min_value=2, max_value=4))
    # Values on a 0.25 grid: distinct values are far more than FEATURE_THRESHOLD apart.
    x = np.array(draw(st.lists(st.integers(-20, 20), min_size=n, max_size=n))) * 0.25
    y = np.array(draw(st.lists(st.integers(0, n_classes - 1), min_size=n, max_size=n)))
    w = np.array(draw(st.lists(st.integers(1, 5), min_size=n, max_size=n)), dtype=np.float64)
    msl = draw(st.integers(min_value=1, max_value=4))
    return x.astype(np.float32), y, w, n_classes, msl


# --- brute force ------------------------------------------------------------------------


@settings(max_examples=200)
@given(separated_feature_data())
def test_matches_brute_force(data):
    x, y, w, n_classes, msl = data
    cands = split_node(x, y, w, min_samples_leaf=msl, n_classes=n_classes)
    expected = brute_force(x, y, w, n_classes, msl)
    assert len(cands) == len(expected)
    if expected:
        thr, gain, n_left, w_left = map(np.array, zip(*expected, strict=True))
        np.testing.assert_array_equal(cands.threshold, thr)
        np.testing.assert_allclose(cands.gain, gain, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(cands.n_left, n_left)
        np.testing.assert_array_equal(cands.weight_left, w_left)
        assert np.all(cands.feature == 0)


@settings(max_examples=200)
@given(separated_feature_data())
def test_table_fields_are_consistent(data):
    x, y, w, n_classes, msl = data
    cands = split_node(x, y, w, min_samples_leaf=msl, n_classes=n_classes)
    if len(cands) == 0:
        return
    total = np.bincount(y, weights=w, minlength=n_classes)
    weight_n, g_t = total.sum(), gini(total)
    w_right = weight_n - cands.weight_left
    np.testing.assert_array_equal(
        cands.weighted_child_impurity,
        w_right * cands.impurity_right + cands.weight_left * cands.impurity_left,
    )
    np.testing.assert_array_equal(cands.gain, g_t - cands.weighted_child_impurity / weight_n)
    assert np.all(np.diff(cands.threshold) > 0)


# --- edge cases -------------------------------------------------------------------------


def test_constant_feature_has_no_candidates():
    assert len(split_node([3.0, 3.0, 3.0, 3.0], [0, 1, 0, 1])) == 0


def test_no_threshold_between_equal_values():
    cands = split_node([1.0, 1.0, 2.0, 2.0, 3.0], [0, 1, 0, 1, 1])
    np.testing.assert_array_equal(cands.threshold, [1.5, 2.5])
    np.testing.assert_array_equal(cands.n_left, [2, 4])


def test_min_samples_leaf_filters_positions():
    x = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    y = [0, 0, 1, 1, 0, 1]
    np.testing.assert_array_equal(split_node(x, y, min_samples_leaf=2).n_left, [2, 3, 4])
    np.testing.assert_array_equal(split_node(x, y, min_samples_leaf=3).n_left, [3])
    assert len(split_node(x, y, min_samples_leaf=4)) == 0


def test_min_samples_leaf_counts_rows_not_weight():
    # The heavy row has weight 5 but is a single row: it cannot be a leaf of 2 on its own.
    cands = split_node([0.0, 1.0, 2.0, 3.0], [0, 0, 1, 1], [5, 1, 1, 1], min_samples_leaf=2)
    np.testing.assert_array_equal(cands.n_left, [2])
    np.testing.assert_array_equal(cands.weight_left, [6.0])


def test_zero_weight_rows_are_ignored():
    with_zero = split_node([0.0, 1.0, 2.0, 3.0], [0, 1, 0, 1], [1, 0, 1, 1])
    without = split_node([0.0, 2.0, 3.0], [0, 0, 1])
    np.testing.assert_array_equal(with_zero.threshold, [1.0, 2.5])
    np.testing.assert_array_equal(with_zero.n_left, without.n_left)
    np.testing.assert_array_equal(with_zero.gain, without.gain)


def test_values_closer_than_feature_threshold_are_equal():
    # Around 0.5 the float32 spacing is 6e-8: two distinct values closer than 1e-7.
    half = np.float32(0.5)
    x = np.array([half, np.nextafter(half, np.float32(1.0)), 2.0, 2.0], dtype=np.float32)
    assert 0 < x[1] - x[0] < 1e-7
    np.testing.assert_array_equal(split_node(x, [0, 1, 0, 1]).n_left, [2])


def test_consecutive_float32_values_do_not_split():
    lo = np.float32(1.0)
    hi = np.nextafter(lo, np.float32(2.0))  # 1.0000001 in float32, 1.19e-7 above 1.0
    # The gap is larger than 1e-7, but lo + FEATURE_THRESHOLD rounds up to hi in float32,
    # so sklearn's test ``hi <= lo + FEATURE_THRESHOLD`` treats them as equal.
    assert hi - lo > FEATURE_THRESHOLD
    assert hi <= lo + FEATURE_THRESHOLD
    assert len(split_node(np.array([lo, hi]), [0, 1])) == 0
    # In float64 the gap would pass the threshold: the comparison must stay in float32.
    assert np.float64(hi) > np.float64(lo) + 1e-7


def test_values_just_above_feature_threshold_split():
    lo = np.float32(0.0)
    hi = np.float32(2e-7)
    assert hi > lo + FEATURE_THRESHOLD
    cands = split_node(np.array([lo, hi]), [0, 1])
    assert len(cands) == 1


def test_threshold_is_float64_midpoint_of_float32_values():
    lo, hi = np.float32(0.1), np.float32(0.3)
    cands = split_node(np.array([lo, hi]), [0, 1])
    assert cands.threshold.dtype == np.float64
    assert cands.threshold[0] == np.float64(lo) / 2.0 + np.float64(hi) / 2.0


def test_midpoint_of_adjacent_float32_values_is_strictly_between():
    # The float64 midpoint of two float32 values is exact, so it never rounds onto the
    # right value: sklearn's fallback to the left value cannot trigger for finite float32
    # data. The splitter keeps the fallback anyway, to mirror sklearn's code.
    lo = np.float32(1e6)
    hi = np.nextafter(lo, np.float32(np.inf))
    cands = split_node(np.array([lo, hi]), [0, 1])
    assert np.float64(lo) < cands.threshold[0] < np.float64(hi)


def test_threshold_never_infinite():
    big = np.finfo(np.float32).max
    cands = split_node(np.array([-big, big], dtype=np.float32), [0, 1])
    assert np.isfinite(cands.threshold).all()
    assert cands.threshold[0] == 0.0


def test_ties_inside_a_feature_keep_ascending_thresholds():
    # The first and last splits are mirror images (a pure child of 1 and a [1, 2] child
    # of 3): same key bit for bit, and the smaller threshold comes first.
    cands = split_node([0.0, 1.0, 2.0, 3.0], [0, 1, 1, 0])
    np.testing.assert_array_equal(cands.threshold, [0.5, 1.5, 2.5])
    assert cands.weighted_child_impurity[0] == cands.weighted_child_impurity[2]


# --- several features, max_features and randomness --------------------------------------


def test_features_follow_rng_permutation_and_thresholds_ascend():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(40, 5))
    y = rng.integers(0, 2, 40)
    cands = split_node(X, y, seed=7)
    order = np.random.default_rng(7).permutation(5)
    visited = cands.feature[np.r_[True, cands.feature[1:] != cands.feature[:-1]]]
    np.testing.assert_array_equal(visited, order)
    for j in range(5):
        assert np.all(np.diff(cands.threshold[cands.feature == j]) > 0)


def test_same_seed_is_bit_identical():
    rng = np.random.default_rng(2)
    X, y = rng.normal(size=(30, 4)), rng.integers(0, 3, 30)
    a, b = split_node(X, y, max_features=2, seed=5), split_node(X, y, max_features=2, seed=5)
    for field in CandidateSplits.__dataclass_fields__:
        np.testing.assert_array_equal(getattr(a, field), getattr(b, field))


@pytest.mark.parametrize("seed", range(20))
def test_max_features_one_visits_exactly_one_feature(seed):
    rng = np.random.default_rng(seed)
    X, y = rng.normal(size=(30, 4)), rng.integers(0, 2, 30)
    assert len(np.unique(split_node(X, y, max_features=1, seed=seed).feature)) == 1


@pytest.mark.parametrize("seed", range(20))
def test_constant_features_do_not_satisfy_max_features(seed):
    # Features 0, 1 and 3 are constant: whatever the order, sampling continues until the
    # only non-constant feature is found.
    X = np.zeros((10, 4))
    X[:, 2] = np.arange(10)
    y = np.arange(10) % 2
    cands = split_node(X, y, max_features=1, seed=seed)
    assert len(cands) > 0
    assert np.all(cands.feature == 2)


def test_all_features_constant_gives_no_candidates():
    assert len(split_node(np.ones((6, 3)), [0, 1, 0, 1, 0, 1], max_features=1)) == 0


@pytest.mark.parametrize("seed", range(20))
def test_non_constant_feature_without_valid_split_counts_as_visited(seed):
    # Feature 0 is non-constant but min_samples_leaf=3 rules out its only split; with
    # max_features=1 it still counts as the drawn feature, as in sklearn.
    X = np.zeros((6, 2))
    X[:, 0] = [0, 0, 0, 0, 0, 1]
    X[:, 1] = np.arange(6)
    y = [0, 0, 0, 1, 1, 1]
    cands = split_node(X, y, min_samples_leaf=3, max_features=1, seed=seed)
    first = np.random.default_rng(seed).permutation(2)[0]
    assert len(cands) == (0 if first == 0 else 1)


# --- against sklearn, one feature -------------------------------------------------------


@st.composite
def one_feature_data(draw):
    n = draw(st.integers(min_value=2, max_value=60))
    n_classes = draw(st.integers(min_value=2, max_value=4))
    x = np.array(draw(st.lists(st.floats(-1e3, 1e3, width=32), min_size=n, max_size=n)))
    y = np.array(draw(st.lists(st.integers(0, n_classes - 1), min_size=n, max_size=n)))
    w = np.array(draw(st.lists(st.integers(0, 4), min_size=n, max_size=n)), dtype=np.float64)
    msl = draw(st.integers(min_value=1, max_value=5))
    return x.astype(np.float32), y, w, n_classes, msl


@settings(max_examples=300)
@given(one_feature_data())
def test_best_candidate_matches_sklearn_stump(data):
    x, y, w, n_classes, msl = data
    if w.sum() == 0:
        return
    keep = w > 0
    cands = split_node(x, y, w, min_samples_leaf=msl, n_classes=n_classes)
    total = np.bincount(y, weights=w, minlength=n_classes)
    if keep.sum() < 2 * msl:
        # No split can leave min_samples_leaf rows on both sides.
        assert len(cands) == 0
        return
    if gini(total) <= EPSILON:
        return  # sklearn makes a pure node a leaf before searching: the builder's job
    stump = SkDecisionTreeClassifier(max_depth=1, min_samples_leaf=msl, random_state=0)
    stump.fit(x[:, None], y, sample_weight=w)
    if len(cands) == 0:
        assert stump.tree_.node_count == 1
        return
    best = np.argmin(cands.weighted_child_impurity)
    assert stump.tree_.node_count == 3
    assert cands.threshold[best] == stump.tree_.threshold[0]
    left, right = stump.tree_.children_left[0], stump.tree_.children_right[0]
    assert cands.impurity_left[best] == stump.tree_.impurity[left]
    assert cands.impurity_right[best] == stump.tree_.impurity[right]
    assert cands.n_left[best] == stump.tree_.n_node_samples[left]
    assert cands.weight_left[best] == stump.tree_.weighted_n_node_samples[left]


def test_candidate_splits_compare_by_identity_and_are_hashable():
    cands = split_node([0.0, 1.0], [0, 1])
    other = split_node([0.0, 1.0], [0, 1])
    assert cands == cands
    assert cands != other
    assert len({cands, other}) == 2


def test_take_and_concatenate_keep_the_node_weight_fraction():
    X = np.array([[0.0, 1.0], [1.0, 0.0], [2.0, 1.0], [3.0, 0.0]], dtype=np.float32)
    y = np.array([0, 0, 1, 1], dtype=np.intp)
    cands = node_candidate_splits(
        X,
        y,
        np.ones(4),
        np.arange(4),
        n_classes=2,
        max_features=2,
        min_samples_leaf=1,
        rng=np.random.default_rng(0),
        weight_fraction=0.25,
    )
    assert cands.weight_fraction == 0.25
    sub = cands.take(np.array([len(cands) - 1, 0]))
    assert sub.weight_fraction == 0.25
    assert len(sub) == 2
    np.testing.assert_array_equal(sub.gain, cands.gain[[len(cands) - 1, 0]])
    assert CandidateSplits.concatenate([], weight_fraction=0.5).weight_fraction == 0.5

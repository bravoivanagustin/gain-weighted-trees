"""Exact distribution of DietterichSelector (spec 02, §2, §4.2 and §6.1; decision 0013)."""

import math

import numpy as np
import pytest
from candidates import make_candidates
from hypothesis import given, settings
from hypothesis import strategies as st

from gwtree import BestSplitSelector, DecisionTreeClassifier, DietterichSelector, SplitSelector
from gwtree._selector import ZERO_GAIN

GAINS = [0.4, 0.2, 0.0, 0.1]  # three positive splits, one null


def test_follows_the_protocol_and_defaults_to_twenty():
    sel = DietterichSelector()
    assert isinstance(sel, SplitSelector)
    assert sel.k == 20


@pytest.mark.parametrize(
    ("k", "expected"),
    [
        # k >= |P|: uniform over the positive splits; the null one never enters.
        (20, [1 / 3, 1 / 3, 0.0, 1 / 3]),
        (3, [1 / 3, 1 / 3, 0.0, 1 / 3]),
        # k < |P|: uniform over the k best.
        (2, [0.5, 0.5, 0.0, 0.0]),
    ],
)
def test_uniform_over_the_k_best_positive_splits(k, expected):
    p = DietterichSelector(k=k).probabilities(make_candidates(gain=GAINS))
    np.testing.assert_allclose(p, expected, rtol=1e-15, atol=0)


def test_zero_gain_splits_never_fill_the_top_k():
    # The original admits zero gain ratio (decision 0013); here five useful splits among many
    # null ones give 1/5 each, not 1/20.
    gains = [0.0] * 30 + [0.1, 0.2, 0.3, 0.4, 0.5] + [1e-17] * 10
    p = DietterichSelector(k=20).probabilities(make_candidates(gain=gains))
    np.testing.assert_allclose(p[30:35], 0.2, rtol=1e-15)
    assert np.all(p[:30] == 0) and np.all(p[35:] == 0)


def test_ties_at_the_border_go_by_canonical_order():
    p = DietterichSelector(k=2).probabilities(make_candidates(gain=[0.1, 0.2, 0.2, 0.2]))
    np.testing.assert_array_equal(p, [0.0, 0.5, 0.5, 0.0])


def test_k_one_is_the_best_selector_even_against_the_gain():
    # The key (sklearn's proxy) decides, not the gain: the second split wins.
    cands = make_candidates(gain=[0.3, 0.3, 0.1], key=[2.0, 1.0, 3.0])
    p = DietterichSelector(k=1).probabilities(cands)
    np.testing.assert_array_equal(p, [0.0, 1.0, 0.0])


@pytest.mark.parametrize("gains", [[0.0, 0.0, 0.0], [1e-17, 0.0, -1e-17], [ZERO_GAIN]])
def test_all_null_gains_choose_like_the_best_selector(gains):
    key = [1.0, 0.5, 2.0][: len(gains)]
    cands = make_candidates(gain=gains, key=key)
    best = BestSplitSelector().select(cands, np.random.default_rng(0))
    p = DietterichSelector().probabilities(cands)
    assert p[best] == 1.0
    assert p.sum() == 1.0


def test_no_candidates():
    sel = DietterichSelector()
    assert sel.probabilities(make_candidates(gain=[])).shape == (0,)
    assert sel.select(make_candidates(gain=[]), np.random.default_rng(0)) is None


@pytest.mark.parametrize("k", [0, -1, 2.0, True, None, "3"])
def test_invalid_k_raises_value_error(k):
    sel = DietterichSelector(k=k)
    with pytest.raises(ValueError, match="k must be"):
        sel.validate()
    with pytest.raises(ValueError, match="k must be"):
        sel.probabilities(make_candidates(gain=GAINS))


def test_fit_validates_even_if_the_root_is_a_leaf():
    clf = DecisionTreeClassifier(selector=DietterichSelector(k=0))
    with pytest.raises(ValueError, match="k must be"):
        clf.fit(np.arange(10.0).reshape(-1, 1), np.zeros(10, dtype=int))


def test_numpy_integer_k_is_accepted():
    p = DietterichSelector(k=np.int64(2)).probabilities(make_candidates(gain=GAINS))
    np.testing.assert_allclose(p, [0.5, 0.5, 0.0, 0.0])


def test_repr():
    assert repr(DietterichSelector(k=5)) == "DietterichSelector(k=5)"


gain_values = st.one_of(
    st.sampled_from([0.0, 1e-17, -1e-17, ZERO_GAIN, 0.5, 0.25]),
    st.floats(min_value=0.0, max_value=0.5, allow_subnormal=False),
)


@settings(max_examples=300, deadline=None)
@given(gains=st.lists(gain_values, min_size=1, max_size=40), k=st.integers(1, 30))
def test_probabilities_are_uniform_over_the_top_positive_splits(gains, k):
    cands = make_candidates(gain=gains)
    p = DietterichSelector(k=k).probabilities(cands)
    assert math.isclose(p.sum(), 1.0, rel_tol=1e-12)
    positive = cands.gain > ZERO_GAIN
    if not positive.any() or k == 1:
        assert np.count_nonzero(p) == 1
        return
    support = np.flatnonzero(p)
    assert len(support) == min(k, positive.sum())
    assert np.all(positive[support])
    np.testing.assert_allclose(p[support], 1 / len(support), rtol=1e-15)
    # Nothing outside the support beats anything inside it.
    outside = positive.copy()
    outside[support] = False
    if outside.any():
        assert cands.gain[outside].max() <= cands.gain[support].min()


def test_rank_follows_the_best_selector_key_not_the_rounded_gain():
    # Three splits tied in the key (sklearn's proxy) whose gains differ only by rounding: the
    # canonical order decides, so k=2 keeps the first two, as k=1 would keep the first.
    eps = np.spacing(0.2)
    cands = make_candidates(gain=[0.2, 0.2, 0.2 + eps, 0.1], key=[1.0, 1.0, 1.0, 2.0])
    np.testing.assert_array_equal(
        DietterichSelector(k=2).probabilities(cands), [0.5, 0.5, 0.0, 0.0]
    )
    np.testing.assert_array_equal(
        DietterichSelector(k=1).probabilities(cands), [1.0, 0.0, 0.0, 0.0]
    )

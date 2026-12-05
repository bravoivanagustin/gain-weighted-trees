"""Exact distribution of GainWeightedSelector (spec 02, §2, §4.1 and §6.1)."""

import math
import warnings
from decimal import Decimal

import numpy as np
import pytest
from candidates import make_candidates
from hypothesis import given, settings
from hypothesis import strategies as st

from gwtree import BestSplitSelector, DecisionTreeClassifier, GainWeightedSelector, SplitSelector
from gwtree._selector import ZERO_GAIN


def softmax(logits):
    q = np.exp(np.asarray(logits) - np.max(logits))
    return q / q.sum()


GAINS = [0.4, 0.2, 0.0, 0.1]  # scores with scale="max": 1, 0.5, (null), 0.25


def expected(kept, logits):
    """Distribution over GAINS that keeps only ``kept`` and renormalizes."""
    p = np.zeros(len(GAINS))
    p[kept] = softmax([logits[i] for i in kept])
    return p


# T = 0.5: logits (s - 1) / T = 0, -1, (null), -1.5
LOGITS = {0: 0.0, 1: -1.0, 3: -1.5}


def test_follows_the_protocol():
    assert isinstance(GainWeightedSelector(temperature=1.0), SplitSelector)


def test_temperature_is_required():
    with pytest.raises(TypeError):
        GainWeightedSelector()


@pytest.mark.parametrize(
    ("params", "kept"),
    [
        ({}, [0, 1, 3]),
        ({"top_k": 2}, [0, 1]),
        ({"top_k": 1}, [0]),
        # Without top-k the probabilities are 0.629, 0.231, 0.140: 0.6 keeps one, 0.7 two.
        ({"top_p": 0.6}, [0]),
        ({"top_p": 0.7}, [0, 1]),
        ({"top_p": 1.0}, [0, 1, 3]),
        # Top-k first: after keeping two, they are 0.731, 0.269, so 0.7 keeps only one.
        ({"top_k": 2, "top_p": 0.7}, [0]),
        ({"top_k": 2, "top_p": 0.75}, [0, 1]),
    ],
)
def test_probabilities_by_hand(params, kept):
    p = GainWeightedSelector(temperature=0.5, **params).probabilities(make_candidates(gain=GAINS))
    np.testing.assert_allclose(p, expected(kept, LOGITS), rtol=1e-12, atol=0)


def test_top_p_reached_exactly_keeps_the_prefix():
    # Two equal gains: 0.5 each, so top_p=0.5 is reached by the first one alone.
    p = GainWeightedSelector(temperature=1.0, top_p=0.5).probabilities(make_candidates(gain=[1, 1]))
    np.testing.assert_array_equal(p, [1.0, 0.0])


def test_scale_weight_uses_the_node_weight_fraction():
    # 0.5 * gain = 0.2, 0.1, 0.05; with T = 0.1 the logits are again 0, -1, -1.5.
    cands = make_candidates(gain=GAINS, weight_fraction=0.5)
    p = GainWeightedSelector(temperature=0.1, scale="weight").probabilities(cands)
    np.testing.assert_allclose(p, expected([0, 1, 3], LOGITS), rtol=1e-12, atol=0)


def test_scale_max_is_invariant_to_the_scale_of_the_gain():
    sel = GainWeightedSelector(temperature=0.3, top_p=0.9)
    a = sel.probabilities(make_candidates(gain=GAINS))
    b = sel.probabilities(make_candidates(gain=np.array(GAINS) * 1e-3))
    np.testing.assert_allclose(a, b, rtol=1e-12, atol=0)


def test_scale_weight_is_not_invariant_to_the_node_weight():
    sel = GainWeightedSelector(temperature=0.1, scale="weight")
    a = sel.probabilities(make_candidates(gain=GAINS, weight_fraction=1.0))
    b = sel.probabilities(make_candidates(gain=GAINS, weight_fraction=0.1))
    assert a[0] > b[0]


def test_tiny_temperature_is_one_hot_on_the_maximum():
    p = GainWeightedSelector(temperature=1e-9).probabilities(make_candidates(gain=GAINS))
    np.testing.assert_array_equal(p, [1.0, 0.0, 0.0, 0.0])


def test_huge_temperature_is_uniform_over_positive_gains():
    p = GainWeightedSelector(temperature=1e9).probabilities(make_candidates(gain=GAINS))
    np.testing.assert_allclose(p, [1 / 3, 1 / 3, 0.0, 1 / 3], atol=1e-6)


def test_null_gains_get_zero_probability_when_some_gain_is_positive():
    gains = [0.0, ZERO_GAIN, 1e-17, 0.3, ZERO_GAIN * 2]
    p = GainWeightedSelector(temperature=1e9).probabilities(make_candidates(gain=gains))
    np.testing.assert_array_equal(p[:3] == 0, True)
    np.testing.assert_allclose(p[3:], [0.5, 0.5], atol=1e-6)


@pytest.mark.parametrize("gains", [[0.0, 0.0, 0.0], [1e-17, 0.0, -1e-17], [ZERO_GAIN]])
def test_all_null_gains_choose_like_the_best_selector(gains):
    # The key says the middle split is best; the selector must follow it, not the gain.
    key = [1.0, 0.5, 2.0][: len(gains)]
    cands = make_candidates(gain=gains, key=key)
    best = BestSplitSelector().select(cands, np.random.default_rng(0))
    p = GainWeightedSelector(temperature=1.0).probabilities(cands)
    assert p[best] == 1.0
    assert p.sum() == 1.0


@pytest.mark.parametrize("params", [{}, {"top_k": 3, "top_p": 0.2, "scale": "weight"}])
def test_zero_temperature_is_the_best_selector(params):
    # Ties in the key: BestSplitSelector takes the first one; so must T = 0.
    cands = make_candidates(gain=[0.3, 0.3, 0.1], key=[1.0, 1.0, 2.0])
    p = GainWeightedSelector(temperature=0.0, **params).probabilities(cands)
    np.testing.assert_array_equal(p, [1.0, 0.0, 0.0])


def test_top_k_breaks_ties_in_canonical_order():
    p = GainWeightedSelector(temperature=1.0, top_k=2).probabilities(
        make_candidates(gain=[0.1, 0.2, 0.2, 0.2])
    )
    np.testing.assert_allclose(p, [0.0, 0.5, 0.5, 0.0], rtol=1e-12)


def test_no_candidates():
    sel = GainWeightedSelector(temperature=1.0)
    assert sel.probabilities(make_candidates(gain=[])).shape == (0,)
    assert sel.select(make_candidates(gain=[]), np.random.default_rng(0)) is None


@pytest.mark.parametrize(
    "params",
    [
        {"temperature": -1.0},
        {"temperature": math.inf},
        {"temperature": math.nan},
        {"temperature": "1"},
        {"temperature": True},
        {"temperature": 1.0, "top_k": 0},
        {"temperature": 1.0, "top_k": 2.0},
        {"temperature": 1.0, "top_k": True},
        {"temperature": 1.0, "top_p": 0.0},
        {"temperature": 1.0, "top_p": 1.5},
        {"temperature": 1.0, "top_p": math.nan},
        {"temperature": 1.0, "scale": "min"},
        {"temperature": 10**400},
        {"temperature": Decimal("0.5")},
    ],
)
def test_invalid_parameters_raise_value_error(params):
    sel = GainWeightedSelector(**params)
    with pytest.raises(ValueError):
        sel.probabilities(make_candidates(gain=GAINS))
    with pytest.raises(ValueError):
        sel.validate()


def test_fit_validates_even_if_the_root_is_a_leaf():
    X = np.arange(10.0).reshape(-1, 1)
    clf = DecisionTreeClassifier(selector=GainWeightedSelector(temperature=-1.0))
    with pytest.raises(ValueError, match="temperature"):
        clf.fit(X, np.zeros(10, dtype=int))


def test_subnormal_temperature_does_not_warn():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        p = GainWeightedSelector(temperature=1e-320).probabilities(make_candidates(gain=GAINS))
    np.testing.assert_array_equal(p, [1.0, 0.0, 0.0, 0.0])


def test_repr():
    sel = GainWeightedSelector(temperature=0.5, top_p=0.9)
    assert (
        repr(sel)
        == "GainWeightedSelector(temperature=0.5, top_k=None, top_p=0.9, scale='max', local_maxima=False)"
    )


# Gains with exact zeros, rounding noise, ties and a wide range of magnitudes.
gain_values = st.one_of(
    st.sampled_from([0.0, 1e-17, -1e-17, ZERO_GAIN, 0.5, 0.25]),
    st.floats(min_value=0.0, max_value=0.5, allow_subnormal=False),
)


@settings(max_examples=300, deadline=None)
@given(
    gains=st.lists(gain_values, min_size=1, max_size=30),
    temperature=st.sampled_from([0.0, 1e-12, 1e-3, 0.05, 1.0, 1e6]),
    top_k=st.one_of(st.none(), st.integers(1, 40)),
    top_p=st.one_of(st.none(), st.floats(min_value=1e-6, max_value=1.0)),
    scale=st.sampled_from(["max", "weight"]),
    weight_fraction=st.sampled_from([1.0, 0.5, 1e-4]),
)
def test_probabilities_are_a_valid_distribution(
    gains, temperature, top_k, top_p, scale, weight_fraction
):
    cands = make_candidates(gain=gains, weight_fraction=weight_fraction)
    sel = GainWeightedSelector(temperature=temperature, top_k=top_k, top_p=top_p, scale=scale)
    p = sel.probabilities(cands)
    assert np.all(np.isfinite(p)) and np.all(p >= 0)
    assert math.isclose(p.sum(), 1.0, rel_tol=1e-12)
    positive = cands.gain > ZERO_GAIN
    if positive.any():
        assert np.all(p[~positive] == 0)
        if top_k is not None:
            assert np.count_nonzero(p) <= top_k
    else:
        assert np.count_nonzero(p) == 1


def test_top_k_ranks_by_the_best_selector_key_not_the_rounded_gain():
    eps = np.spacing(0.2)
    cands = make_candidates(gain=[0.2, 0.2, 0.2 + eps, 0.1], key=[1.0, 1.0, 1.0, 2.0])
    p = GainWeightedSelector(temperature=1.0, top_k=2).probabilities(cands)
    assert p[2] == 0.0 and p[3] == 0.0
    np.testing.assert_allclose(p[:2], [0.5, 0.5], rtol=1e-12)

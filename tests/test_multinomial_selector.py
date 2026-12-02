"""Exact distribution of MultinomialSelector (spec 02, §2, §4.3 and §6.1; decision 0013).

The expected values follow the official code (github.com/jiawangbai/Multinomial-Random-Forest,
``Tree.py`` and ``utils.py``): per-feature best gain, min-max, ``softmax((B/2) * x)``, and a
uniform stage when max == min.
"""

import math
import warnings

import numpy as np
import pytest
from candidates import make_candidates
from hypothesis import given, settings
from hypothesis import strategies as st

from gwtree import BestSplitSelector, DecisionTreeClassifier, MultinomialSelector, SplitSelector
from gwtree._selector import ZERO_GAIN


def softmax(logits):
    q = np.exp(np.asarray(logits, dtype=float) - np.max(logits))
    return q / q.sum()


# Feature 0 has three thresholds, feature 1 two tied ones, feature 2 a single null one.
GAINS = [0.4, 0.1, 0.0, 0.2, 0.2, 0.0]
FEATURES = [0, 0, 0, 1, 1, 2]


def test_follows_the_protocol_and_defaults_to_the_paper():
    sel = MultinomialSelector()
    assert isinstance(sel, SplitSelector)
    assert (sel.b1, sel.b2) == (10.0, 10.0)


def test_two_stages_by_hand():
    # Stage 1: best gains 0.4, 0.2, 0.0 -> min-max 1, 0.5, 0 -> logits (b1/2) * that = 2, 1, 0.
    # Stage 2 (b2/2 = 3): feature 0 gains 0.4, 0.1, 0.0 -> 1, 0.25, 0 -> logits 3, 0.75, 0;
    # feature 1 is tied (uniform); feature 2 has one threshold.
    p = MultinomialSelector(b1=4.0, b2=6.0).probabilities(
        make_candidates(gain=GAINS, feature=FEATURES)
    )
    pf = softmax([2.0, 1.0, 0.0])
    expected = np.concatenate(
        [pf[0] * softmax([3.0, 0.75, 0.0]), pf[1] * np.array([0.5, 0.5]), [pf[2]]]
    )
    np.testing.assert_allclose(p, expected, rtol=1e-12, atol=0)


def test_null_gains_keep_positive_probability():
    p = MultinomialSelector().probabilities(make_candidates(gain=GAINS, feature=FEATURES))
    assert np.all(p > 0)


def test_zero_b_is_uniform_by_feature_then_by_threshold():
    p = MultinomialSelector(b1=0.0, b2=0.0).probabilities(
        make_candidates(gain=GAINS, feature=FEATURES)
    )
    np.testing.assert_allclose(p, [1 / 9, 1 / 9, 1 / 9, 1 / 6, 1 / 6, 1 / 3], rtol=1e-12)


def test_a_single_feature_has_a_degenerate_first_stage():
    # One feature: stage 1 picks it for sure; stage 2 alone decides.
    p = MultinomialSelector(b1=10.0, b2=2.0).probabilities(
        make_candidates(gain=[0.3, 0.0, 0.15], feature=[5, 5, 5])
    )
    np.testing.assert_allclose(p, softmax([1.0, 0.0, 0.5]), rtol=1e-12)


def test_rounding_noise_counts_as_zero():
    # 1e-17 and 0 are the same null gain; without the tolerance min-max would stretch them.
    p = MultinomialSelector().probabilities(
        make_candidates(gain=[0.3, 1e-17, 0.0], feature=[0, 0, 0])
    )
    assert p[1] == p[2]


def test_a_stage_within_zero_gain_is_uniform():
    # Two splits that tie up to rounding (decision 0013): uniform, not e^(b/2) to 1.
    p = MultinomialSelector().probabilities(
        make_candidates(gain=[0.2, 0.2 + 1e-15], feature=[0, 0])
    )
    np.testing.assert_array_equal(p, [0.5, 0.5])


def test_probabilities_do_not_depend_on_the_feature_order():
    a = MultinomialSelector(b1=3.0, b2=5.0).probabilities(
        make_candidates(gain=GAINS, feature=FEATURES)
    )
    order = [5, 3, 4, 0, 1, 2]  # feature 2 first, then 1, then 0
    b = MultinomialSelector(b1=3.0, b2=5.0).probabilities(
        make_candidates(gain=np.array(GAINS)[order], feature=np.array(FEATURES)[order])
    )
    np.testing.assert_allclose(b, a[order], rtol=1e-12)


@pytest.mark.parametrize("gains", [[0.0, 0.0, 0.0], [1e-17, 0.0, -1e-17], [ZERO_GAIN]])
def test_all_null_gains_choose_like_the_best_selector(gains):
    key = [1.0, 0.5, 2.0][: len(gains)]
    cands = make_candidates(gain=gains, key=key)
    best = BestSplitSelector().select(cands, np.random.default_rng(0))
    p = MultinomialSelector().probabilities(cands)
    assert p[best] == 1.0
    assert p.sum() == 1.0


def test_no_candidates():
    sel = MultinomialSelector()
    assert sel.probabilities(make_candidates(gain=[])).shape == (0,)
    assert sel.select(make_candidates(gain=[]), np.random.default_rng(0)) is None


@pytest.mark.parametrize(
    "params",
    [
        {"b1": -1.0},
        {"b1": math.inf},
        {"b1": math.nan},
        {"b1": "1"},
        {"b1": True},
        {"b2": -1.0},
        {"b2": math.inf},
        {"b2": None},
        {"b2": 10**400},
    ],
)
def test_invalid_parameters_raise_value_error(params):
    sel = MultinomialSelector(**params)
    name = next(iter(params))
    with pytest.raises(ValueError, match=name):
        sel.validate()
    with pytest.raises(ValueError, match=name):
        sel.probabilities(make_candidates(gain=GAINS))


def test_fit_validates_even_if_the_root_is_a_leaf():
    clf = DecisionTreeClassifier(selector=MultinomialSelector(b2=-1.0))
    with pytest.raises(ValueError, match="b2"):
        clf.fit(np.arange(10.0).reshape(-1, 1), np.zeros(10, dtype=int))


def test_huge_b_concentrates_on_the_best_split_without_warnings():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        p = MultinomialSelector(b1=1e300, b2=1e300).probabilities(
            make_candidates(gain=GAINS, feature=FEATURES)
        )
    np.testing.assert_array_equal(p, [1.0, 0, 0, 0, 0, 0])


def test_repr():
    assert repr(MultinomialSelector(b1=5, b2=2.5)) == "MultinomialSelector(b1=5, b2=2.5)"


gain_values = st.one_of(
    st.sampled_from([0.0, 1e-17, -1e-17, ZERO_GAIN, 0.5, 0.25]),
    st.floats(min_value=0.0, max_value=0.5, allow_subnormal=False),
)


@settings(max_examples=300, deadline=None)
@given(
    splits=st.lists(st.tuples(gain_values, st.integers(0, 4)), min_size=1, max_size=30),
    b1=st.floats(0.0, 20.0),
    b2=st.floats(0.0, 20.0),
)
def test_probabilities_are_a_valid_distribution(splits, b1, b2):
    # Group by feature, as the splitter does (features contiguous, any order).
    splits = sorted(splits, key=lambda s: s[1])
    cands = make_candidates(gain=[g for g, _ in splits], feature=[f for _, f in splits])
    p = MultinomialSelector(b1=b1, b2=b2).probabilities(cands)
    assert np.all(np.isfinite(p))
    assert math.isclose(p.sum(), 1.0, rel_tol=1e-12)
    if np.any(cands.gain > ZERO_GAIN):
        # Logits lie in [0, 10]: every candidate keeps some probability, nulls included.
        assert np.all(p > 0)
        # Each feature's mass is its stage-1 probability, which favours the better feature.
        best = {f: cands.gain[cands.feature == f].max() for f in np.unique(cands.feature)}
        mass = {f: p[cands.feature == f].sum() for f in best}
        top = max(best, key=best.get)
        assert mass[top] >= max(mass.values()) - 1e-12
    else:
        assert np.count_nonzero(p) == 1

"""``select`` samples from ``probabilities`` and draws a fixed amount of randomness (spec 02, §2
and §6.2): one uniform per sampled node, two for MultinomialSelector (feature, then threshold).

The seeds are fixed, so these tests are deterministic. If one fails, investigate; do not change
the seed to make it pass (as with decision 0006).
"""

import numpy as np
import pytest
from candidates import make_candidates
from scipy.stats import chisquare
from test_gain_weighted_selector import GAINS

from gwtree import (
    BestSplitSelector,
    DietterichSelector,
    GainWeightedSelector,
    MultinomialSelector,
)

N_DRAWS = 20_000

# One feature with many thresholds, a binary-like feature and null gains, in canonical order.
MIXED_GAINS = [0.05, 0.12, 0.2, 0.19, 0.0, 0.08, 0.3, 1e-17, 0.01, 0.29]
MIXED_FEATURES = [0, 0, 0, 0, 0, 1, 2, 2, 3, 3]

CASES = [
    (GainWeightedSelector(temperature=0.5), GAINS, None, 1.0),
    (GainWeightedSelector(temperature=0.2, top_k=4), MIXED_GAINS, MIXED_FEATURES, 1.0),
    (GainWeightedSelector(temperature=0.1, top_p=0.8), MIXED_GAINS, MIXED_FEATURES, 1.0),
    (GainWeightedSelector(temperature=0.02, scale="weight"), MIXED_GAINS, MIXED_FEATURES, 0.3),
    (DietterichSelector(), MIXED_GAINS, MIXED_FEATURES, 1.0),
    (DietterichSelector(k=3), MIXED_GAINS, MIXED_FEATURES, 1.0),
    (DietterichSelector(k=2), GAINS, None, 1.0),
    (MultinomialSelector(), MIXED_GAINS, MIXED_FEATURES, 1.0),
    (MultinomialSelector(b1=4.0, b2=6.0), MIXED_GAINS, MIXED_FEATURES, 1.0),
    (MultinomialSelector(b1=0.0, b2=0.0), MIXED_GAINS, MIXED_FEATURES, 1.0),
    # Features not in ascending order: the first draw follows their canonical order.
    (MultinomialSelector(b1=2.0, b2=2.0), MIXED_GAINS, [3, 3, 3, 3, 3, 0, 2, 2, 1, 1], 1.0),
]


def n_uniforms(selector):
    return 2 if isinstance(selector, MultinomialSelector) else 1


@pytest.mark.parametrize(("selector", "gains", "feature", "weight_fraction"), CASES)
def test_select_samples_from_probabilities(selector, gains, feature, weight_fraction):
    cands = make_candidates(gain=gains, feature=feature, weight_fraction=weight_fraction)
    p = selector.probabilities(cands)
    rng = np.random.default_rng(0)
    counts = np.bincount([selector.select(cands, rng) for _ in range(N_DRAWS)], minlength=len(p))

    # Never picks a split with probability 0.
    assert np.all(counts[p == 0] == 0)
    # Chi-square on the splits with p > 1e-3; the rest pooled into one cell.
    big = p > 1e-3
    observed = np.append(counts[big], counts[~big].sum())
    expected = np.append(p[big], p[~big].sum()) * N_DRAWS
    keep = expected > 0
    assert chisquare(observed[keep], expected[keep]).pvalue > 1e-3


def rng_after(seed, n_random):
    rng = np.random.default_rng(seed)
    for _ in range(n_random):
        rng.random()
    return rng.bit_generator.state


@pytest.mark.parametrize(("selector", "gains", "feature", "weight_fraction"), CASES)
def test_sampling_draws_a_fixed_number_of_uniforms(selector, gains, feature, weight_fraction):
    cands = make_candidates(gain=gains, feature=feature, weight_fraction=weight_fraction)
    rng = np.random.default_rng(7)
    selector.select(cands, rng)
    assert rng.bit_generator.state == rng_after(7, n_uniforms(selector))


NOT_SAMPLED = [
    GainWeightedSelector(temperature=1.0),
    DietterichSelector(),
    DietterichSelector(k=1),
    MultinomialSelector(),
]


@pytest.mark.parametrize("selector", NOT_SAMPLED, ids=repr)
@pytest.mark.parametrize("gains", [[0.0, 0.0], [1e-17, 0.0]], ids=["zero", "rounding-noise"])
def test_all_null_gains_draw_nothing_and_match_best(selector, gains):
    cands = make_candidates(gain=gains, key=[2.0, 1.0])
    rng = np.random.default_rng(7)
    k = selector.select(cands, rng)
    assert k == BestSplitSelector().select(cands, rng) == 1
    assert rng.bit_generator.state == rng_after(7, 0)


def test_zero_temperature_draws_nothing():
    cands = make_candidates(gain=MIXED_GAINS, feature=MIXED_FEATURES)
    rng = np.random.default_rng(7)
    k = GainWeightedSelector(temperature=0.0, top_p=0.5).select(cands, rng)
    assert k == BestSplitSelector().select(cands, rng)
    assert rng.bit_generator.state == rng_after(7, 0)


def test_dietterich_k_one_draws_nothing():
    cands = make_candidates(gain=MIXED_GAINS, feature=MIXED_FEATURES)
    rng = np.random.default_rng(7)
    k = DietterichSelector(k=1).select(cands, rng)
    assert k == BestSplitSelector().select(cands, rng)
    assert rng.bit_generator.state == rng_after(7, 0)


GREEDY = [GainWeightedSelector(temperature=0.0), DietterichSelector(k=1)]


@pytest.mark.parametrize("selector", [c[0] for c in CASES] + NOT_SAMPLED + GREEDY, ids=repr)
@pytest.mark.parametrize("gains", [MIXED_GAINS, [0.0] * len(MIXED_GAINS)], ids=["mixed", "null"])
def test_select_returns_python_int(selector, gains):
    cands = make_candidates(gain=gains, feature=MIXED_FEATURES)
    k = selector.select(cands, np.random.default_rng(0))
    assert type(k) is int


def test_a_draw_at_the_end_of_the_cumulative_sum_lands_on_a_positive_split():
    # The cumulative sum can end slightly below 1; a uniform above it must not fall on the
    # trailing null split.
    class EdgeRng:
        def random(self):
            return np.nextafter(1.0, 0.0)

    cands = make_candidates(gain=[0.1, 0.2, 0.3, 0.0])
    k = GainWeightedSelector(temperature=0.7).select(cands, EdgeRng())
    assert k == 2


def test_multinomial_draws_the_feature_first_in_canonical_order():
    # Uniforms of 0 pick the first feature in canonical order (3, not the lowest id 0), then
    # its first threshold.
    class ZeroRng:
        def random(self):
            return 0.0

    cands = make_candidates(gain=[0.1, 0.2, 0.3, 0.4], feature=[3, 3, 0, 0])
    assert MultinomialSelector(b1=0.0, b2=0.0).select(cands, ZeroRng()) == 0

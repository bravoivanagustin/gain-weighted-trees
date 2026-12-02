"""``select`` samples from ``probabilities`` and draws a fixed amount of randomness (spec 02, §2
and §6.2).

The seeds are fixed, so these tests are deterministic. If one fails, investigate; do not change
the seed to make it pass (as with decision 0006).
"""

import numpy as np
import pytest
from candidates import make_candidates
from scipy.stats import chisquare
from test_gain_weighted_selector import GAINS

from gwtree import BestSplitSelector, GainWeightedSelector

N_DRAWS = 20_000

# One feature with many thresholds, a binary-like feature and null gains, in canonical order.
MIXED_GAINS = [0.05, 0.12, 0.2, 0.19, 0.0, 0.08, 0.3, 1e-17, 0.01, 0.29]
MIXED_FEATURES = [0, 0, 0, 0, 0, 1, 2, 2, 3, 3]

CASES = [
    (GainWeightedSelector(temperature=0.5), GAINS, None, 1.0),
    (GainWeightedSelector(temperature=0.2, top_k=4), MIXED_GAINS, MIXED_FEATURES, 1.0),
    (GainWeightedSelector(temperature=0.1, top_p=0.8), MIXED_GAINS, MIXED_FEATURES, 1.0),
    (GainWeightedSelector(temperature=0.02, scale="weight"), MIXED_GAINS, MIXED_FEATURES, 0.3),
]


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
def test_sampling_draws_exactly_one_uniform(selector, gains, feature, weight_fraction):
    cands = make_candidates(gain=gains, feature=feature, weight_fraction=weight_fraction)
    rng = np.random.default_rng(7)
    selector.select(cands, rng)
    assert rng.bit_generator.state == rng_after(7, 1)


@pytest.mark.parametrize("gains", [[0.0, 0.0], [1e-17, 0.0]], ids=["zero", "rounding-noise"])
def test_all_null_gains_draw_nothing_and_match_best(gains):
    cands = make_candidates(gain=gains, key=[2.0, 1.0])
    rng = np.random.default_rng(7)
    k = GainWeightedSelector(temperature=1.0).select(cands, rng)
    assert k == BestSplitSelector().select(cands, rng) == 1
    assert rng.bit_generator.state == rng_after(7, 0)


def test_zero_temperature_draws_nothing():
    cands = make_candidates(gain=MIXED_GAINS, feature=MIXED_FEATURES)
    rng = np.random.default_rng(7)
    k = GainWeightedSelector(temperature=0.0, top_p=0.5).select(cands, rng)
    assert k == BestSplitSelector().select(cands, rng)
    assert rng.bit_generator.state == rng_after(7, 0)


def test_select_returns_python_int():
    cands = make_candidates(gain=GAINS)
    k = GainWeightedSelector(temperature=1.0).select(cands, np.random.default_rng(0))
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

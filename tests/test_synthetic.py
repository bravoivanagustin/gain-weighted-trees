"""The synthetic generators reproduce the Bayes errors reported in R20.

The Bayes classifier of each generator is written from its definition, and its error on
a large sample is compared with R20's table (waveform 13.2 %, twonorm 2.3 %, threenorm
10.5 %, ringnorm 1.3 %). A wrong mean, sign or variance moves these errors by much more
than the tolerance.

R20 (TR 460, p. 6) estimated its table on one Monte Carlo set of 18,000 points, so the
tolerance includes that set's standard error. It matters for ringnorm: with R20's
definition (a = 1/sqrt(20), checked against the text) the exact Bayes error is ~1.49 %,
2.1 of R20's standard errors from its 1.3 %; a = 2/sqrt(20) would give ~1.23 %.
"""

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.special import logsumexp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import synthetic  # noqa: E402


def _log_normal(X, mean, var):
    d = X.shape[1]
    return -0.5 * (((X - mean) ** 2).sum(axis=1) / var + d * np.log(2 * np.pi * var))


def bayes_twonorm(X):
    return (X.sum(axis=1) < 0).astype(int)


def bayes_threenorm(X):
    a = 2 / np.sqrt(synthetic.D)
    ones = np.full(synthetic.D, a)
    alternating = a * np.where(np.arange(synthetic.D) % 2 == 0, 1.0, -1.0)
    class0 = np.logaddexp(_log_normal(X, ones, 1), _log_normal(X, -ones, 1)) - np.log(2)
    return (_log_normal(X, alternating, 1) > class0).astype(int)


def bayes_ringnorm(X):
    a = 1 / np.sqrt(synthetic.D)
    return (_log_normal(X, a, 1) > _log_normal(X, 0, 4)).astype(int)


def bayes_waveform(X):
    u = np.arange(1001)[:, None] / 1000
    scores = []
    for i, j in synthetic.WAVEFORM_PAIRS:
        means = u * synthetic.WAVEFORM_BASES[i] + (1 - u) * synthetic.WAVEFORM_BASES[j]
        # log mean_u N(x; mean_u, I); the constant is the same for every class
        sq = (X**2).sum(1)[:, None] - 2 * X @ means.T + (means**2).sum(1)[None, :]
        scores.append(logsumexp(-0.5 * sq, axis=1))
    return np.argmax(np.stack(scores, axis=1), axis=1)


R20_MC_POINTS = 18_000
CASES = [
    ("twonorm", bayes_twonorm, 0.023, 200_000),
    ("threenorm", bayes_threenorm, 0.105, 200_000),
    ("ringnorm", bayes_ringnorm, 0.013, 200_000),
    ("waveform", bayes_waveform, 0.132, 40_000),
]


@pytest.mark.parametrize("name, bayes, expected, n", CASES, ids=[c[0] for c in CASES])
def test_bayes_error_matches_r20(name, bayes, expected, n):
    X, y = synthetic.GENERATORS[name](n, np.random.default_rng(0))
    error = np.mean(bayes(X.astype(np.float64)) != y)
    se = np.sqrt(expected * (1 - expected) * (1 / n + 1 / R20_MC_POINTS))
    # R20 rounds to 0.1 percentage points; allow that plus 4 standard errors of the
    # difference between our sample and R20's Monte Carlo set.
    assert abs(error - expected) <= 0.0005 + 4 * se, f"{name}: {error:.4f} vs {expected}"


@pytest.mark.parametrize("name", list(synthetic.GENERATORS))
def test_shapes_types_and_balanced_classes(name):
    X, y = synthetic.GENERATORS[name](30_000, np.random.default_rng(1))
    d = 21 if name == "waveform" else 20
    n_classes = 3 if name == "waveform" else 2
    assert X.shape == (30_000, d) and X.dtype == np.float32
    assert y.dtype == np.intp and set(np.unique(y)) == set(range(n_classes))
    np.testing.assert_allclose(np.bincount(y) / len(y), 1 / n_classes, atol=0.015)


@pytest.mark.parametrize("name", list(synthetic.GENERATORS))
def test_same_seed_same_data(name):
    a = synthetic.GENERATORS[name](100, np.random.default_rng(7))
    b = synthetic.GENERATORS[name](100, np.random.default_rng(7))
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(a[1], b[1])


def test_waveform_bases_match_waveform_c():
    h = synthetic.WAVEFORM_BASES
    # Peaks of height 6 at 6, 14 and 10; zero at both ends; each base spans 11 points.
    assert list(h.argmax(axis=1)) == [6, 14, 10]
    assert (h.max(axis=1) == 6).all()
    assert (h[:, 0] == 0).all() and (h[:, 20] == 0).all()
    assert list((h > 0).sum(axis=1)) == [11, 11, 11]

"""Tests for split selectors (spec 01, §4.2 and §7.1)."""

import numpy as np

from gwtree._selector import BestSplitSelector, SplitSelector
from gwtree._splitter import CandidateSplits


def make_candidates(weighted_child_impurity, gain=None):
    key = np.asarray(weighted_child_impurity, dtype=np.float64)
    m = len(key)
    return CandidateSplits(
        feature=np.arange(m, dtype=np.intp),
        threshold=np.arange(m, dtype=np.float64),
        gain=np.zeros(m) if gain is None else np.asarray(gain, dtype=np.float64),
        weighted_child_impurity=key,
        n_left=np.ones(m, dtype=np.intp),
        weight_left=np.ones(m),
        impurity_left=np.zeros(m),
        impurity_right=np.zeros(m),
    )


def test_best_selector_follows_the_protocol():
    assert isinstance(BestSplitSelector(), SplitSelector)


def test_returns_index_of_minimum_key():
    rng = np.random.default_rng(0)
    assert BestSplitSelector().select(make_candidates([3.0, 1.0, 2.0]), rng) == 1


def test_ties_return_first_occurrence():
    rng = np.random.default_rng(0)
    assert BestSplitSelector().select(make_candidates([2.0, 1.0, 5.0, 1.0]), rng) == 1


def test_uses_weighted_child_impurity_not_gain():
    # The key is sklearn's proxy; gain is only for phase 2 and can round differently.
    cands = make_candidates([2.0, 1.0], gain=[0.9, 0.1])
    assert BestSplitSelector().select(cands, np.random.default_rng(0)) == 1


def test_no_candidates_returns_none():
    assert BestSplitSelector().select(make_candidates([]), np.random.default_rng(0)) is None


def test_returns_python_int():
    result = BestSplitSelector().select(make_candidates([1.0, 0.5]), np.random.default_rng(0))
    assert type(result) is int


def test_does_not_consume_randomness():
    rng = np.random.default_rng(3)
    before = rng.bit_generator.state
    BestSplitSelector().select(make_candidates([1.0, 0.5, 0.5]), rng)
    assert rng.bit_generator.state == before


def test_repr():
    assert repr(BestSplitSelector()) == "BestSplitSelector()"

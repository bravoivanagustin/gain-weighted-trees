"""Tests for split selectors (spec 01, §4.2 and §7.1)."""

import numpy as np
from candidates import make_candidates

from gwtree._selector import BestSplitSelector, SplitSelector


def test_best_selector_follows_the_protocol():
    assert isinstance(BestSplitSelector(), SplitSelector)


def test_returns_index_of_minimum_key():
    rng = np.random.default_rng(0)
    assert BestSplitSelector().select(make_candidates(key=[3.0, 1.0, 2.0]), rng) == 1


def test_ties_return_first_occurrence():
    rng = np.random.default_rng(0)
    assert BestSplitSelector().select(make_candidates(key=[2.0, 1.0, 5.0, 1.0]), rng) == 1


def test_uses_weighted_child_impurity_not_gain():
    # The key is sklearn's proxy; gain is only for phase 2 and can round differently.
    cands = make_candidates(key=[2.0, 1.0], gain=[0.9, 0.1])
    assert BestSplitSelector().select(cands, np.random.default_rng(0)) == 1


def test_no_candidates_returns_none():
    assert BestSplitSelector().select(make_candidates(key=[]), np.random.default_rng(0)) is None


def test_returns_python_int():
    result = BestSplitSelector().select(make_candidates(key=[1.0, 0.5]), np.random.default_rng(0))
    assert type(result) is int


def test_does_not_consume_randomness():
    rng = np.random.default_rng(3)
    before = rng.bit_generator.state
    BestSplitSelector().select(make_candidates(key=[1.0, 0.5, 0.5]), rng)
    assert rng.bit_generator.state == before


def test_repr():
    assert repr(BestSplitSelector()) == "BestSplitSelector()"

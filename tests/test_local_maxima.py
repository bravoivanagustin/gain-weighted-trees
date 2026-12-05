"""Local maxima variant of GainWeightedSelector (Q3, decision 0021, spec 02 §4.4)."""

import numpy as np
import pytest
from candidates import make_candidates
from hypothesis import given, settings
from hypothesis import strategies as st
from test_tree_builder import assert_same_tree, noisy_data

from gwtree import BestSplitSelector, DecisionTreeClassifier, GainWeightedSelector
from gwtree._selector import ZERO_GAIN, _best, _local_maxima
from gwtree._splitter import node_candidate_splits


def mask(gain, feature=None):
    feature = [0] * len(gain) if feature is None else feature
    return list(np.flatnonzero(_local_maxima(make_candidates(gain=gain, feature=feature))))


@pytest.mark.parametrize(
    "gain, expected",
    [
        ([1, 3, 2, 4, 4, 1], [1, 3]),  # a peak and a plateau, which keeps its first split
        ([5, 3, 3, 2], [0]),  # a plateau on a slope is not a maximum; edges count as worse
        ([1, 2, 3], [2]),
        ([2, 2, 2], [0]),  # a flat feature is one plateau: one split
        ([0.7], [0]),
        ([0, 0, 0.1, 0, 0], [2]),
    ],
)
def test_local_maxima_within_one_feature(gain, expected):
    assert mask(gain) == expected


def test_features_are_separate_sequences():
    # The same key on both sides of a feature border is not a plateau.
    assert mask([1, 2, 2, 1], feature=[0, 0, 1, 1]) == [1, 2]
    assert mask([3, 1, 1, 3], feature=[0, 0, 1, 1]) == [0, 3]


def test_empty_candidates():
    assert mask([]) == []


def test_probabilities_are_the_softmax_over_the_local_maxima():
    gain = [0.1, 0.4, 0.3, 0.2, 0.25, 0.0]
    feature = [0, 0, 0, 1, 1, 1]
    cands = make_candidates(gain=gain, feature=feature)
    p = GainWeightedSelector(temperature=0.5, local_maxima=True).probabilities(cands)
    kept = [1, 4]  # feature 0 peaks at 0.4; feature 1 at 0.25
    logits = np.array([gain[i] / 0.4 for i in kept]) / 0.5
    want = np.zeros(len(gain))
    want[kept] = np.exp(logits - logits.max()) / np.exp(logits - logits.max()).sum()
    np.testing.assert_allclose(p, want)


def test_top_p_applies_after_the_filter():
    gain = [0.1, 0.4, 0.3, 0.2, 0.25, 0.0]
    feature = [0, 0, 0, 1, 1, 1]
    cands = make_candidates(gain=gain, feature=feature)
    p = GainWeightedSelector(temperature=0.01, top_p=0.9, local_maxima=True).probabilities(cands)
    assert np.flatnonzero(p).tolist() == [1]


def test_without_the_flag_nothing_changes():
    cands = make_candidates(gain=[0.1, 0.4, 0.3, 0.2], feature=[0, 0, 0, 1])
    a = GainWeightedSelector(temperature=0.3).probabilities(cands)
    b = GainWeightedSelector(temperature=0.3, local_maxima=False).probabilities(cands)
    np.testing.assert_array_equal(a, b)
    assert np.count_nonzero(a) == 4


@pytest.mark.parametrize("value", [1, 0, "yes", None])
def test_local_maxima_must_be_a_bool(value):
    with pytest.raises(ValueError, match="local_maxima"):
        GainWeightedSelector(temperature=1.0, local_maxima=value).validate()


@settings(max_examples=200, deadline=None)
@given(
    st.lists(
        st.lists(st.sampled_from([0.0, 0.1, 0.2, 0.3, 0.5]), min_size=1, max_size=6),
        min_size=1,
        max_size=4,
    )
)
def test_the_best_split_always_survives(blocks):
    gain = [g for b in blocks for g in b]
    feature = [i for i, b in enumerate(blocks) for _ in b]
    cands = make_candidates(gain=gain, feature=feature)
    assert _local_maxima(cands)[_best(cands)]
    p = GainWeightedSelector(temperature=1e-9, local_maxima=True).probabilities(cands)
    if max(gain) > ZERO_GAIN:  # tied best splits share the probability
        assert p[np.array(gain) == max(gain)].sum() == pytest.approx(1.0)


def test_real_nodes_keep_fewer_candidates():
    X, y = noisy_data(n=300, d=3, n_classes=2, seed=1)
    cands = node_candidate_splits(
        X.astype(np.float32),
        y,
        np.ones(len(y)),
        np.arange(len(y)),
        n_classes=2,
        max_features=3,
        min_samples_leaf=1,
        rng=np.random.default_rng(0),
    )
    m = _local_maxima(cands)
    assert 3 <= m.sum() < len(cands) / 3
    for f in np.unique(cands.feature):  # every feature keeps at least its best split
        assert m[cands.feature == f].any()


def test_temperature_zero_is_still_cart():
    X, y = noisy_data()
    best = DecisionTreeClassifier(random_state=3, selector=BestSplitSelector()).fit(X, y)
    lm = DecisionTreeClassifier(
        random_state=3, selector=GainWeightedSelector(temperature=0.0, local_maxima=True)
    ).fit(X, y)
    assert_same_tree(best.tree_, lm.tree_)


def test_a_tree_with_local_maxima_fits_and_is_reproducible():
    X, y = noisy_data()
    sel = GainWeightedSelector(temperature=0.5, local_maxima=True)
    a = DecisionTreeClassifier(random_state=5, selector=sel).fit(X, y)
    b = DecisionTreeClassifier(random_state=5, selector=sel).fit(X, y)
    assert_same_tree(a.tree_, b.tree_)
    assert a.score(X, y) > 0.9

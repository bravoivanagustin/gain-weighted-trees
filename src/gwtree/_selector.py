"""Split selectors: the only place that decides which candidate split a node uses.

New strategies implement ``SplitSelector`` without touching the builder or the splitter.
Random selectors also expose ``probabilities(candidates)``, the exact distribution that
``select`` samples from (spec 02, §2).
"""

import math
from numbers import Integral, Real
from typing import Protocol, runtime_checkable

import numpy as np

from gwtree._splitter import CandidateSplits


@runtime_checkable
class SplitSelector(Protocol):
    def select(self, candidates: CandidateSplits, rng: np.random.Generator) -> int | None:
        """Index of the chosen split in ``candidates``, or ``None`` to make the node a leaf."""
        ...


def _best(candidates: CandidateSplits) -> int:
    """BestSplitSelector's choice: the first minimum of ``weighted_child_impurity``."""
    return int(np.argmin(candidates.weighted_child_impurity))


class BestSplitSelector:
    """CART: a split of maximum gain, chosen as sklearn does.

    Takes the first minimum of ``weighted_child_impurity`` (``wR*G_R + wL*G_L``), the
    negative of sklearn's ``proxy_impurity_improvement``. The first occurrence reproduces
    sklearn's strict ``>``: ties within a feature go to the smallest threshold, and ties
    between features follow the order in which the splitter drew them. ``gain`` is not
    used because two mathematically tied splits can round differently in it.
    """

    def select(self, candidates: CandidateSplits, rng: np.random.Generator) -> int | None:
        if len(candidates) == 0:
            return None
        return _best(candidates)

    def __repr__(self):
        return "BestSplitSelector()"


# A gain at or below this is null: rounding can leave ~1e-17 where the exact gain is 0, and
# Gini is below 1, so an absolute tolerance is enough (decision 0011).
ZERO_GAIN = 1e-12

# Slack when the cumulative probability is compared against top_p.
_TOP_P_SLACK = 1e-12


def _sample(p: np.ndarray, rng: np.random.Generator) -> int:
    """Index drawn from ``p`` with exactly one ``rng.random()``, by inverting the cumsum."""
    u = rng.random()
    k = int(np.searchsorted(np.cumsum(p), u, side="right"))
    # The cumsum can end slightly below 1; never land past the last possible split.
    return min(k, int(np.flatnonzero(p)[-1]))


def _is_finite_nonnegative(value) -> bool:
    """A real number (not a bool) that is finite and >= 0; never raises."""
    if not isinstance(value, Real) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(value) and value >= 0
    except (OverflowError, TypeError, ValueError):
        return False


def _is_positive_int(value) -> bool:
    return isinstance(value, Integral) and not isinstance(value, bool) and value >= 1


def _by_rank(candidates: CandidateSplits, indices: np.ndarray) -> np.ndarray:
    """``indices`` from best to worst split, ties in canonical order.

    Ranks by ``weighted_child_impurity``, the key BestSplitSelector uses, and not by ``gain``:
    within a node both give the same order mathematically, but two tied splits can round
    differently in ``gain`` (spec 02, §2).
    """
    return indices[np.argsort(candidates.weighted_child_impurity[indices], kind="stable")]


def _local_maxima(candidates: CandidateSplits) -> np.ndarray:
    """Mask of the local maxima of the gain within each feature (decision 0021).

    Within a feature, candidates are in ascending threshold order. Neighbors with the same
    key (``weighted_child_impurity``, lower = more gain) form a plateau; a plateau is a
    local maximum if its key is strictly lower than its neighbor plateaus in the same
    feature (a feature's edge counts as a worse neighbor). Each such plateau keeps only its
    first candidate, the smallest threshold.
    """
    m = len(candidates)
    mask = np.zeros(m, dtype=bool)
    if m == 0:
        return mask
    key, feature = candidates.weighted_child_impurity, candidates.feature
    new_run = np.ones(m, dtype=bool)
    new_run[1:] = (feature[1:] != feature[:-1]) | (key[1:] != key[:-1])
    start = np.flatnonzero(new_run)
    value, run_feature = key[start], feature[start]
    left = np.full(len(start), np.inf)
    right = np.full(len(start), np.inf)
    same_prev = run_feature[1:] == run_feature[:-1]
    left[1:][same_prev] = value[:-1][same_prev]
    right[:-1][same_prev] = value[1:][same_prev]
    mask[start[(value < left) & (value < right)]] = True
    return mask


class _SamplingSelector:
    """Rules shared by the random selectors (spec 02, §2).

    No candidates gives ``None``; a node where every gain is null, or the subclass's exact
    greedy limit (``_is_greedy``), chooses like ``BestSplitSelector`` without drawing.
    Otherwise ``probabilities`` comes from ``_distribution`` and ``select`` from ``_draw``,
    which by default draws one uniform from that distribution.
    """

    def _is_greedy(self) -> bool:
        return False

    def _not_sampled(self, candidates: CandidateSplits) -> bool:
        return self._is_greedy() or not np.any(candidates.gain > ZERO_GAIN)

    def probabilities(self, candidates: CandidateSplits) -> np.ndarray:
        self.validate()
        if len(candidates) == 0:
            return np.zeros(0)
        if self._not_sampled(candidates):
            p = np.zeros(len(candidates))
            p[_best(candidates)] = 1.0
            return p
        return self._distribution(candidates)

    def select(self, candidates: CandidateSplits, rng: np.random.Generator) -> int | None:
        if len(candidates) == 0:
            return None
        if self._not_sampled(candidates):
            return _best(candidates)
        return self._draw(candidates, rng)

    def _draw(self, candidates: CandidateSplits, rng: np.random.Generator) -> int:
        return _sample(self._distribution(candidates), rng)


class GainWeightedSelector(_SamplingSelector):
    """Softmax over the gain, with temperature, top-k and top-p (spec 02, §4.1).

    Over the splits with positive gain, the score is ``g / max(g)`` (``scale="max"``, the
    main variant) or ``weight_fraction * g`` (``scale="weight"``, the declared secondary
    variant); then ``softmax(score / temperature)``, keep the ``top_k`` best ranked,
    renormalize, keep the shortest prefix reaching ``top_p``, renormalize. Splits with null
    gain get probability 0 unless every gain is null; then, and when ``temperature == 0``,
    it chooses exactly like ``BestSplitSelector`` and draws no randomness (decisions
    0008–0011).

    ``temperature`` has no default on purpose: with ``scale="max"`` scores lie in (0, 1], so
    ``temperature=1`` is close to uniform when there are many splits.

    ``local_maxima=True`` (Q3, decision 0021) first drops the splits that are not local
    maxima of the gain within their feature. The node's best split always survives, so
    ``temperature == 0`` is still CART and ``max(g)`` does not change.
    """

    def __init__(self, temperature, top_k=None, top_p=None, scale="max", local_maxima=False):
        self.temperature = temperature
        self.top_k = top_k
        self.top_p = top_p
        self.scale = scale
        self.local_maxima = local_maxima

    def validate(self):
        """Raise ``ValueError`` if a parameter is invalid. ``fit`` calls it once (spec 02, §2)."""
        if not _is_finite_nonnegative(self.temperature):
            raise ValueError(f"temperature must be a finite real >= 0, got {self.temperature!r}.")
        k = self.top_k
        if k is not None and not _is_positive_int(k):
            raise ValueError(f"top_k must be None or an int >= 1, got {k!r}.")
        p = self.top_p
        if p is not None and not (_is_finite_nonnegative(p) and 0 < p <= 1):
            raise ValueError(f"top_p must be None or a real in (0, 1], got {p!r}.")
        if self.scale not in ("max", "weight"):
            raise ValueError(f"scale must be 'max' or 'weight', got {self.scale!r}.")
        if not isinstance(self.local_maxima, bool):
            raise ValueError(f"local_maxima must be a bool, got {self.local_maxima!r}.")

    def _is_greedy(self):
        return self.temperature == 0

    def _distribution(self, candidates: CandidateSplits) -> np.ndarray:
        keep = candidates.gain > ZERO_GAIN
        if self.local_maxima:
            keep &= _local_maxima(candidates)
        positive = np.flatnonzero(keep)
        gain = candidates.gain[positive]
        score = gain / gain.max() if self.scale == "max" else candidates.weight_fraction * gain
        # A tiny temperature sends the logits to -inf, whose exp is the wanted 0.
        with np.errstate(over="ignore"):
            q = np.exp((score - score.max()) / self.temperature)

        # Most likely first. Sorting by rank, not by q, so that splits whose q underflowed
        # to 0 still keep their place.
        order = _by_rank(candidates, positive)
        if self.top_k is not None:
            order = order[: self.top_k]
        kept = q[np.searchsorted(positive, order)]
        kept = kept / kept.sum()
        if self.top_p is not None:
            n = int(np.searchsorted(np.cumsum(kept), self.top_p - _TOP_P_SLACK)) + 1
            order = order[:n]
            kept = kept[:n] / kept[:n].sum()
        p = np.zeros(len(candidates))
        p[order] = kept
        return p

    def __repr__(self):
        return (
            f"GainWeightedSelector(temperature={self.temperature!r}, top_k={self.top_k!r}, "
            f"top_p={self.top_p!r}, scale={self.scale!r}, local_maxima={self.local_maxima!r})"
        )


class DietterichSelector(_SamplingSelector):
    """Uniform among the ``k`` splits of highest gain (Dietterich, 2000; spec 02, §4.2).

    Flat: every threshold is a candidate. Only splits with positive gain enter, and with
    fewer than ``k`` of them it is uniform over those (decision 0013: the original also
    admits zero gain ratio). Ties at the top-k border go by canonical order. ``k=1``, and a
    node where every gain is null, choose exactly like ``BestSplitSelector`` and draw no
    randomness.
    """

    def __init__(self, k=20):
        self.k = k

    def validate(self):
        """Raise ``ValueError`` if ``k`` is invalid. ``fit`` calls it once (spec 02, §2)."""
        if not _is_positive_int(self.k):
            raise ValueError(f"k must be an int >= 1, got {self.k!r}.")

    def _is_greedy(self):
        return self.k == 1

    def _distribution(self, candidates: CandidateSplits) -> np.ndarray:
        top = _by_rank(candidates, np.flatnonzero(candidates.gain > ZERO_GAIN))[: self.k]
        p = np.zeros(len(candidates))
        p[top] = 1.0 / len(top)
        return p

    def __repr__(self):
        return f"DietterichSelector(k={self.k!r})"


def _minmax_softmax(gain: np.ndarray, half_b: float) -> np.ndarray:
    """``softmax(half_b * minmax(gain))``; uniform if the range is at most ZERO_GAIN."""
    lo, hi = gain.min(), gain.max()
    if hi - lo <= ZERO_GAIN:
        return np.full(len(gain), 1.0 / len(gain))
    z = half_b * (gain - lo) / (hi - lo)
    q = np.exp(z - z.max())
    return q / q.sum()


class MultinomialSelector(_SamplingSelector):
    """Two-stage sampling of Multinomial Random Forest (Bai et al., 2022; spec 02, §4.3).

    First the feature, with ``softmax((b1/2) * minmax(G))`` over each feature's best gain;
    then, within it, the threshold with ``softmax((b2/2) * minmax(g))``. Every candidate
    enters, null gains included, as in the official code. Our additions (decision 0013):
    gains at or below ``ZERO_GAIN`` count as 0, a stage whose range is at most ``ZERO_GAIN``
    is uniform, and a node where every gain is null chooses like ``BestSplitSelector``
    without drawing randomness. Each sampled ``select`` draws two uniforms: feature, then
    threshold.

    There is no exact greedy limit: large ``b`` splits the mass among tied splits.
    """

    def __init__(self, b1=10.0, b2=10.0):
        self.b1 = b1
        self.b2 = b2

    def validate(self):
        """Raise ``ValueError`` if a parameter is invalid. ``fit`` calls it once (spec 02, §2)."""
        for name in ("b1", "b2"):
            value = getattr(self, name)
            if not _is_finite_nonnegative(value):
                raise ValueError(f"{name} must be a finite real >= 0, got {value!r}.")

    @staticmethod
    def _features(candidates: CandidateSplits):
        """Gains with nulls set to 0, and where each feature's block starts and ends.

        The splitter emits each feature as one contiguous block, in canonical order
        (spec 01, §4.1), so the blocks are the features in the order the first draw uses.
        """
        gain = np.where(candidates.gain > ZERO_GAIN, candidates.gain, 0.0)
        feature = candidates.feature
        starts = np.flatnonzero(np.r_[True, feature[1:] != feature[:-1]])
        ends = np.r_[starts[1:], len(feature)]
        return gain, starts, ends

    def _feature_distribution(self, gain, starts):
        return _minmax_softmax(np.maximum.reduceat(gain, starts), self.b1 / 2)

    def _distribution(self, candidates: CandidateSplits) -> np.ndarray:
        """Joint probability ``p(feature) * p(threshold | feature)`` of every candidate."""
        gain, starts, ends = self._features(candidates)
        p = np.zeros(len(candidates))
        for a, b, pf in zip(starts, ends, self._feature_distribution(gain, starts), strict=True):
            p[a:b] = pf * _minmax_softmax(gain[a:b], self.b2 / 2)
        return p

    def _draw(self, candidates: CandidateSplits, rng: np.random.Generator) -> int:
        gain, starts, ends = self._features(candidates)
        j = _sample(self._feature_distribution(gain, starts), rng)
        a, b = starts[j], ends[j]
        return int(a + _sample(_minmax_softmax(gain[a:b], self.b2 / 2), rng))

    def __repr__(self):
        return f"MultinomialSelector(b1={self.b1!r}, b2={self.b2!r})"

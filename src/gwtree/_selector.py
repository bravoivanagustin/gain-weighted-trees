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


class _SamplingSelector:
    """Shared ``probabilities`` and ``select`` for selectors that draw once per node.

    Subclasses implement ``validate`` and ``_distribution(candidates)``, which returns
    ``(greedy, None)`` when the node is not sampled (BestSplitSelector's index, no RNG drawn)
    or ``(None, p)`` with the distribution to sample from (spec 02, §2).
    """

    def probabilities(self, candidates: CandidateSplits) -> np.ndarray:
        self.validate()
        if len(candidates) == 0:
            return np.zeros(0)
        greedy, p = self._distribution(candidates)
        if greedy is not None:
            p = np.zeros(len(candidates))
            p[greedy] = 1.0
        return p

    def select(self, candidates: CandidateSplits, rng: np.random.Generator) -> int | None:
        if len(candidates) == 0:
            return None
        greedy, p = self._distribution(candidates)
        return greedy if greedy is not None else _sample(p, rng)


class GainWeightedSelector(_SamplingSelector):
    """Softmax over the gain, with temperature, top-k and top-p (spec 02, §4.1).

    Over the splits with positive gain, the score is ``g / max(g)`` (``scale="max"``, the
    main variant) or ``weight_fraction * g`` (``scale="weight"``, the declared secondary
    variant); then ``softmax(score / temperature)``, keep the ``top_k`` most likely,
    renormalize, keep the shortest prefix reaching ``top_p``, renormalize. Splits with null
    gain get probability 0 unless every gain is null; then, and when ``temperature == 0``,
    it chooses exactly like ``BestSplitSelector`` and draws no randomness (decisions
    0008–0011).

    ``temperature`` has no default on purpose: with ``scale="max"`` scores lie in (0, 1], so
    ``temperature=1`` is close to uniform when there are many splits.
    """

    def __init__(self, temperature, top_k=None, top_p=None, scale="max"):
        self.temperature = temperature
        self.top_k = top_k
        self.top_p = top_p
        self.scale = scale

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

    def _distribution(self, candidates: CandidateSplits):
        """``(greedy, p)``: BestSplitSelector's index if the node is not sampled, else ``p``.

        Exactly one of the two is ``None`` when there are candidates.
        """
        if self.temperature == 0 or not np.any(candidates.gain > ZERO_GAIN):
            return _best(candidates), None

        positive = np.flatnonzero(candidates.gain > ZERO_GAIN)
        gain = candidates.gain[positive]
        score = gain / gain.max() if self.scale == "max" else candidates.weight_fraction * gain
        # A tiny temperature sends the logits to -inf, whose exp is the wanted 0.
        with np.errstate(over="ignore"):
            q = np.exp((score - score.max()) / self.temperature)

        # Most likely first; ties keep the canonical order. Sorting by gain, not by q, so
        # that splits whose q underflowed to 0 still keep their rank.
        order = np.argsort(-gain, kind="stable")
        if self.top_k is not None:
            order = order[: self.top_k]
        kept = q[order] / q[order].sum()
        if self.top_p is not None:
            n = int(np.searchsorted(np.cumsum(kept), self.top_p - _TOP_P_SLACK)) + 1
            order = order[:n]
            kept = kept[:n] / kept[:n].sum()
        p = np.zeros(len(candidates))
        p[positive[order]] = kept
        return None, p

    def __repr__(self):
        return (
            f"GainWeightedSelector(temperature={self.temperature!r}, top_k={self.top_k!r}, "
            f"top_p={self.top_p!r}, scale={self.scale!r})"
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

    def _distribution(self, candidates: CandidateSplits):
        if self.k == 1 or not np.any(candidates.gain > ZERO_GAIN):
            return _best(candidates), None
        positive = np.flatnonzero(candidates.gain > ZERO_GAIN)
        top = positive[np.argsort(-candidates.gain[positive], kind="stable")[: self.k]]
        p = np.zeros(len(candidates))
        p[top] = 1.0 / len(top)
        return None, p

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


class MultinomialSelector:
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
    def _groups(candidates: CandidateSplits):
        """Gains with nulls set to 0, and each feature's candidates, by first appearance."""
        gain = np.where(candidates.gain > ZERO_GAIN, candidates.gain, 0.0)
        features, first = np.unique(candidates.feature, return_index=True)
        groups = [np.flatnonzero(candidates.feature == f) for f in features[np.argsort(first)]]
        return gain, groups

    def _feature_distribution(self, gain, groups):
        return _minmax_softmax(np.array([gain[g].max() for g in groups]), self.b1 / 2)

    def probabilities(self, candidates: CandidateSplits) -> np.ndarray:
        """Joint probability ``p(feature) * p(threshold | feature)`` of every candidate."""
        self.validate()
        p = np.zeros(len(candidates))
        if len(candidates) == 0:
            return p
        if not np.any(candidates.gain > ZERO_GAIN):
            p[_best(candidates)] = 1.0
            return p
        gain, groups = self._groups(candidates)
        for group, pf in zip(groups, self._feature_distribution(gain, groups), strict=True):
            p[group] = pf * _minmax_softmax(gain[group], self.b2 / 2)
        return p

    def select(self, candidates: CandidateSplits, rng: np.random.Generator) -> int | None:
        if len(candidates) == 0:
            return None
        if not np.any(candidates.gain > ZERO_GAIN):
            return _best(candidates)
        gain, groups = self._groups(candidates)
        group = groups[_sample(self._feature_distribution(gain, groups), rng)]
        return int(group[_sample(_minmax_softmax(gain[group], self.b2 / 2), rng)])

    def __repr__(self):
        return f"MultinomialSelector(b1={self.b1!r}, b2={self.b2!r})"

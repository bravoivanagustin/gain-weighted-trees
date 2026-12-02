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
        return int(np.argmin(candidates.weighted_child_impurity))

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


class GainWeightedSelector:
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
        if k is not None and not (isinstance(k, Integral) and not isinstance(k, bool) and k >= 1):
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
            return int(np.argmin(candidates.weighted_child_impurity)), None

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

    def __repr__(self):
        return (
            f"GainWeightedSelector(temperature={self.temperature!r}, top_k={self.top_k!r}, "
            f"top_p={self.top_p!r}, scale={self.scale!r})"
        )

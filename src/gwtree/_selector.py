"""Split selectors: the only place that decides which candidate split a node uses.

New strategies (phase 2) implement ``SplitSelector`` without touching the builder or the
splitter.
"""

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

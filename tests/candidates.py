"""Hand-built CandidateSplits for selector tests (shared by several test modules)."""

import numpy as np

from gwtree._splitter import CandidateSplits


def make_candidates(*, gain=None, key=None, feature=None, weight_fraction=1.0):
    """Candidates with the given gains and/or proxy keys (``weighted_child_impurity``).

    Without ``key``, the key ranks splits like the gain does (lower key = more gain); without
    ``gain``, every gain is 0. ``feature`` defaults to one feature per split.
    """
    if gain is None and key is None:
        raise ValueError("give gain, key or both")
    m = len(gain) if gain is not None else len(key)
    gain = np.zeros(m) if gain is None else np.asarray(gain, dtype=np.float64)
    key = -gain if key is None else np.asarray(key, dtype=np.float64)
    return CandidateSplits(
        feature=np.arange(m, dtype=np.intp) if feature is None else np.asarray(feature),
        threshold=np.arange(m, dtype=np.float64),
        gain=gain,
        weighted_child_impurity=key,
        n_left=np.ones(m, dtype=np.intp),
        weight_left=np.ones(m),
        impurity_left=np.zeros(m),
        impurity_right=np.zeros(m),
        weight_fraction=weight_fraction,
    )

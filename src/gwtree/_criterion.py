"""Gini impurity from weighted class counts (spec 01, §5.1)."""

import numpy as np


def gini(wcounts):
    """Gini impurity ``1 - sum(c_k**2) / W**2`` of weighted class counts.

    Parameters
    ----------
    wcounts : array-like of shape (..., n_classes)
        Weighted class counts. Every row must have a positive total; the splitter never
        builds an empty child.

    Returns
    -------
    ndarray of shape (...)
        Impurity of each row, as float64.

    Notes
    -----
    Same formula and order of operations as sklearn's ``Gini`` criterion
    (``_criterion.pyx``): first ``sum(c**2)``, then ``1 - sum(c**2) / (W * W)``. Do not
    rewrite it as ``1 - sum((c / W)**2)`` or ``sum(p * (1 - p))``: they round differently.

    NumPy sums in a different order than sklearn's sequential loop, but with integer counts
    every product and sum is an exact integer in float64 (while ``W < 2**26``), so the
    only rounding is the final division and the result is bit-identical.
    """
    wcounts = np.asarray(wcounts, dtype=np.float64)
    sq_count = (wcounts * wcounts).sum(axis=-1)
    weighted_n = wcounts.sum(axis=-1)
    return 1.0 - sq_count / (weighted_n * weighted_n)

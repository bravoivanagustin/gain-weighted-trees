"""Table of every candidate split of a node (spec 01, §4.1, §5.2 and §5.5).

The splitter returns **all** valid splits with their gain, not only the best one: that is
what lets phase 2 sample among them. Do not "optimize" it into returning the maximum.
"""

from dataclasses import dataclass, fields

import numpy as np

from gwtree._criterion import gini

# sklearn 1.8, ``_partitioner.pxd``: ``cdef const float32_t FEATURE_THRESHOLD = 1e-7``.
# Additions and comparisons against it are done in float32 on purpose (decision 0003).
FEATURE_THRESHOLD = np.float32(1e-7)


# eq=False: the fields are arrays, so the generated __eq__ and __hash__ would raise.
@dataclass(frozen=True, eq=False)
class CandidateSplits:
    """Every valid split of a node, in canonical order.

    Features appear in the order they were drawn (§5.5); within a feature, thresholds are
    ascending. All arrays have shape ``(m,)``.
    """

    feature: np.ndarray  # intp
    threshold: np.ndarray  # float64
    gain: np.ndarray  # float64, G_t - (wL*G_L + wR*G_R) / W
    weighted_child_impurity: np.ndarray  # float64, wR*G_R + wL*G_L (sklearn's proxy key)
    n_left: np.ndarray  # intp, rows on the left
    weight_left: np.ndarray  # float64, total weight on the left
    impurity_left: np.ndarray  # float64
    impurity_right: np.ndarray  # float64
    # Node-level scalar, not per split (listed in NODE_FIELDS): W_t / W_root, the node's
    # share of the tree's total weight (spec 02, §3). Used by GainWeightedSelector(scale=
    # "weight").
    weight_fraction: float = 1.0

    NODE_FIELDS = ("weight_fraction",)

    def __len__(self):
        return len(self.feature)

    @classmethod
    def _split_fields(cls):
        return [f.name for f in fields(cls) if f.name not in cls.NODE_FIELDS]

    @classmethod
    def concatenate(cls, parts, *, weight_fraction=1.0):
        """Join per-feature tables of one node and attach the node-level values."""
        if not parts:
            empty = {name: np.empty(0) for name in cls._split_fields()}
            empty["feature"] = np.empty(0, dtype=np.intp)
            empty["n_left"] = np.empty(0, dtype=np.intp)
            return cls(**empty, weight_fraction=weight_fraction)
        return cls(
            **{
                name: np.concatenate([getattr(p, name) for p in parts])
                for name in cls._split_fields()
            },
            weight_fraction=weight_fraction,
        )

    def take(self, indices):
        """The splits at ``indices``, in that order, with the same node-level values."""
        return type(self)(
            **{name: getattr(self, name)[indices] for name in self._split_fields()},
            **{name: getattr(self, name) for name in self.NODE_FIELDS},
        )


def _feature_splits(xj, y, w, n_classes, min_samples_leaf, feature, total, impurity):
    """Candidate splits of one feature, or ``None`` if the feature is constant.

    ``xj`` (float32), ``y`` (intp) and ``w`` (float64, all > 0) hold the node's rows;
    ``total`` and ``impurity`` are the node's weighted class counts and Gini.
    """
    order = np.argsort(xj, kind="stable")
    xs = xj[order]
    if xs[-1] <= xs[0] + FEATURE_THRESHOLD:
        return None

    n = len(xs)
    # Position i splits xs[:i + 1] | xs[i + 1:]. Rows count for min_samples_leaf, not weight.
    n_left = np.arange(1, n, dtype=np.intp)
    valid = (
        (xs[1:] > xs[:-1] + FEATURE_THRESHOLD)
        & (n_left >= min_samples_leaf)
        & (n - n_left >= min_samples_leaf)
    )
    pos = np.flatnonzero(valid)

    ys = y[order]
    ws = w[order]
    onehot = np.zeros((n, n_classes))
    onehot[np.arange(n), ys] = ws
    # With integer weights these cumulative counts are exact, whatever the summation order.
    left = np.cumsum(onehot, axis=0)[pos]
    right = total - left
    weight_n = total.sum()
    weight_left = left.sum(axis=1)
    weight_right = weight_n - weight_left
    impurity_left = gini(left)
    impurity_right = gini(right)
    # Same sum order as sklearn's proxy, -wR*G_R - wL*G_L (``_criterion.pyx``).
    weighted_child_impurity = weight_right * impurity_right + weight_left * impurity_left

    # Midpoint as in ``_splitter.pyx``: sum of halves, in float64.
    lo = xs[pos].astype(np.float64)
    hi = xs[pos + 1].astype(np.float64)
    threshold = lo / 2.0 + hi / 2.0
    fallback = (threshold == hi) | np.isinf(threshold)
    threshold[fallback] = lo[fallback]

    return CandidateSplits(
        feature=np.full(len(pos), feature, dtype=np.intp),
        threshold=threshold,
        gain=impurity - weighted_child_impurity / weight_n,
        weighted_child_impurity=weighted_child_impurity,
        n_left=n_left[pos],
        weight_left=weight_left,
        impurity_left=impurity_left,
        impurity_right=impurity_right,
    )


def node_candidate_splits(
    X, y, w, idx, *, n_classes, max_features, min_samples_leaf, rng, weight_fraction=1.0
):
    """All candidate splits of the node made of rows ``idx``.

    Parameters
    ----------
    X : ndarray of shape (n_samples, n_features), float32
    y : ndarray of shape (n_samples,), intp, encoded classes
    w : ndarray of shape (n_samples,), float64 with integer values
    idx : ndarray of int
        Rows of the node: non-empty, all with positive weight. Not checked here: the
        builder drops zero-weight rows and ``fit`` validates integer weights (§2, §5.4).
    n_classes, max_features, min_samples_leaf : int
        ``max_features`` and ``min_samples_leaf`` already resolved to absolute counts.
    rng : numpy.random.Generator
    weight_fraction : float, default=1.0
        The node's weight over the root's, stored in the result (spec 02, §3).

    Notes
    -----
    Features are visited in the order of ``rng.permutation(n_features)``, also when
    ``max_features == n_features``, because that order breaks ties between features.
    Sampling stops once ``max_features`` features were drawn **and** at least one of them
    was not constant, or when features run out, as in sklearn's ``node_split_best``.
    A non-constant feature without a valid split (because of ``min_samples_leaf``) still
    counts as a non-constant draw.
    """
    yn = y[idx]
    wn = w[idx]
    total = np.bincount(yn, weights=wn, minlength=n_classes)
    impurity = gini(total)

    parts = []
    n_constant = 0
    # n_visited counts the features drawn before this one.
    for n_visited, feature in enumerate(rng.permutation(X.shape[1])):
        if n_visited >= max_features and n_visited > n_constant:
            break
        splits = _feature_splits(
            X[idx, feature], yn, wn, n_classes, min_samples_leaf, feature, total, impurity
        )
        if splits is None:
            n_constant += 1
        elif len(splits):
            parts.append(splits)
    return CandidateSplits.concatenate(parts, weight_fraction=weight_fraction)

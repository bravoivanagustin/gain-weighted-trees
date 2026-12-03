"""Tree structure and depth-first builder (spec 01, §3 and §5.4).

The arrays follow the conventions of ``sklearn.tree._tree.Tree`` so both trees can be
compared field by field.
"""

from dataclasses import dataclass
from numbers import Integral

import numpy as np

from gwtree._criterion import gini
from gwtree._splitter import node_candidate_splits

TREE_LEAF = -1  # children_left / children_right of a leaf
TREE_UNDEFINED = -2  # feature and threshold of a leaf
EPSILON = np.finfo(np.float64).eps


@dataclass(eq=False)
class Tree:
    """Parallel arrays indexed by node id, nodes in preorder (left child first)."""

    children_left: np.ndarray  # intp, TREE_LEAF in leaves
    children_right: np.ndarray  # intp, TREE_LEAF in leaves
    feature: np.ndarray  # intp, TREE_UNDEFINED in leaves
    threshold: np.ndarray  # float64, TREE_UNDEFINED in leaves
    impurity: np.ndarray  # float64, Gini of the weighted counts
    n_node_samples: np.ndarray  # intp, rows with positive weight
    weighted_n_node_samples: np.ndarray  # float64, total weight
    value: np.ndarray  # float64 (n_nodes, n_classes), weighted class fractions
    # Diagnostics (spec 02, §5; decision 0009), TREE_LEAF in leaves; not sklearn fields.
    n_candidates: np.ndarray  # intp, candidate splits the splitter found in the node
    n_feature_candidates: np.ndarray  # intp, how many of them were on the chosen feature
    max_depth: int
    node_count: int
    n_features: int

    def compute_feature_importances(self, normalize=True):
        """Normalized total impurity decrease per feature, as ``_tree.pyx`` computes it.

        Contributions ``W_t*G_t - W_L*G_L - W_R*G_R`` are added node by node in preorder
        (``np.add.at`` is unbuffered and goes in index order), divided by the root weight
        and (with ``normalize``) divided by their ``np.sum``, all in sklearn's order of
        operations. Same signature as ``sklearn.tree._tree.Tree``.
        """
        importances = np.zeros(self.n_features)
        internal = np.flatnonzero(self.children_left != TREE_LEAF)
        left, right = self.children_left[internal], self.children_right[internal]
        wn, g = self.weighted_n_node_samples, self.impurity
        contribution = wn[internal] * g[internal] - wn[left] * g[left] - wn[right] * g[right]
        np.add.at(importances, self.feature[internal], contribution)
        importances /= wn[0]
        if normalize:
            normalizer = np.sum(importances)
            if normalizer > 0.0:
                importances /= normalizer
        return importances

    def apply(self, X):
        """Leaf id of each row of ``X`` (float32), walking all rows one level at a time."""
        node = np.zeros(X.shape[0], dtype=np.intp)
        rows = np.arange(X.shape[0])
        while rows.size:
            current = node[rows]
            internal = self.children_left[current] != TREE_LEAF
            rows, current = rows[internal], current[internal]
            # float32 against float64 thresholds, as in sklearn's predict: x <= thr goes left.
            go_left = X[rows, self.feature[current]] <= self.threshold[current]
            node[rows] = np.where(
                go_left, self.children_left[current], self.children_right[current]
            )
        return node


def _improvement(candidates, impurity, weighted_n, weighted_n_samples, k=slice(None)):
    """Weighted impurity decrease of every split, as ``impurity_improvement`` in sklearn.

    Same formula and order of operations as ``_criterion.pyx``; ``gain`` would round
    differently at the ``min_impurity_decrease`` boundary. Element-wise float64 numpy
    operations round exactly like the scalar ones. ``k`` selects one split or all.
    """
    weight_left = candidates.weight_left[k]
    weight_right = weighted_n - weight_left
    return (weighted_n / weighted_n_samples) * (
        impurity
        - weight_right / weighted_n * candidates.impurity_right[k]
        - weight_left / weighted_n * candidates.impurity_left[k]
    )


def build_tree(
    X,
    y,
    w,
    *,
    n_classes,
    max_depth,
    min_samples_split,
    min_samples_leaf,
    min_impurity_decrease,
    max_features,
    selector,
    rng,
):
    """Grow a tree depth first, with the stopping rules of sklearn's builder.

    ``X`` is float32, ``y`` intp encoded classes, ``w`` float64 integer weights with a
    positive total. Hyperparameters are already validated and resolved to absolute
    values; ``max_depth`` may be ``None``.
    """
    weighted_n_samples = w.sum()  # W_root: zero-weight rows add nothing
    nodes = []  # (n_node_samples, weighted_n_node_samples, impurity, value) per node
    split_of = {}  # node id -> (feature, threshold, n_candidates, n_feature_candidates)
    children = {}  # parent id -> [left id, right id]
    max_depth_seen = 0

    # Stack of (rows, depth, parent, is_left); the right child is pushed first so the
    # left subtree is built first and node ids come out in preorder, as in sklearn.
    stack = [(np.flatnonzero(w > 0), 0, TREE_LEAF, False)]
    while stack:
        idx, depth, parent, is_left = stack.pop()
        node_id = len(nodes)
        if parent != TREE_LEAF:
            children.setdefault(parent, [TREE_LEAF, TREE_LEAF])[0 if is_left else 1] = node_id
        max_depth_seen = max(max_depth_seen, depth)

        wcounts = np.bincount(y[idx], weights=w[idx], minlength=n_classes)
        n = len(idx)
        weighted_n = wcounts.sum()
        impurity = gini(wcounts)
        nodes.append((n, weighted_n, impurity, wcounts / weighted_n))

        # Leaf before searching (``_tree.pyx``, DepthFirstTreeBuilder).
        if (
            (max_depth is not None and depth >= max_depth)
            or n < min_samples_split
            or n < 2 * min_samples_leaf
            or impurity <= EPSILON
        ):
            continue

        candidates = node_candidate_splits(
            X,
            y,
            w,
            idx,
            n_classes=n_classes,
            max_features=max_features,
            min_samples_leaf=min_samples_leaf,
            rng=rng,
            weight_fraction=weighted_n / weighted_n_samples,
        )
        # The diagnostics count the splitter's candidates, before the filter (decision 0009).
        found = candidates
        # With min_impurity_decrease > 0, only splits that pass it are offered to the
        # selector, so a random selector cannot draw a failing split and stop a node that a
        # passing split would have split (decision 0012). With BestSplitSelector this is the
        # same as checking only the best split, as sklearn does, unless the best and another
        # split sit within rounding error of the threshold.
        if min_impurity_decrease > 0 and len(candidates):
            passes = (
                _improvement(candidates, impurity, weighted_n, weighted_n_samples) + EPSILON
                >= min_impurity_decrease
            )
            if not passes.all():
                candidates = candidates.take(np.flatnonzero(passes))
        k = selector.select(candidates, rng)
        if k is None:
            continue
        if isinstance(k, bool) or not isinstance(k, Integral) or not 0 <= k < len(candidates):
            raise ValueError(
                f"{selector!r}.select returned {k!r}; expected None or an int in "
                f"[0, {len(candidates)})."
            )

        improvement = _improvement(candidates, impurity, weighted_n, weighted_n_samples, k)
        if improvement + EPSILON < min_impurity_decrease:
            continue

        feature = int(candidates.feature[k])
        # Keep the threshold as np.float64: a Python float is a "weak" scalar under NumPy 2
        # promotion, so the comparison would run in float32 and could round the midpoint
        # onto the right value, sending every row left. float32 against float64, as in
        # sklearn and in Tree.apply.
        threshold = candidates.threshold[k]
        split_of[node_id] = (
            feature,
            threshold,
            len(found),
            int(np.count_nonzero(found.feature == feature)),
        )
        goes_left = X[idx, feature] <= threshold
        if np.count_nonzero(goes_left) != candidates.n_left[k]:
            raise RuntimeError(
                f"Split of node {node_id} sends {np.count_nonzero(goes_left)} rows left, but "
                f"the splitter counted {candidates.n_left[k]}. This is a bug."
            )
        stack.append((idx[~goes_left], depth + 1, node_id, False))
        stack.append((idx[goes_left], depth + 1, node_id, True))

    node_count = len(nodes)
    n_node_samples, weighted_n_node_samples, impurity, value = zip(*nodes, strict=True)
    children_left = np.full(node_count, TREE_LEAF, dtype=np.intp)
    children_right = np.full(node_count, TREE_LEAF, dtype=np.intp)
    feature = np.full(node_count, TREE_UNDEFINED, dtype=np.intp)
    threshold = np.full(node_count, float(TREE_UNDEFINED))
    n_candidates = np.full(node_count, TREE_LEAF, dtype=np.intp)
    n_feature_candidates = np.full(node_count, TREE_LEAF, dtype=np.intp)
    for node_id, (left, right) in children.items():
        children_left[node_id], children_right[node_id] = left, right
    for node_id, (f, thr, n_cand, n_feat) in split_of.items():
        feature[node_id], threshold[node_id] = f, thr
        n_candidates[node_id], n_feature_candidates[node_id] = n_cand, n_feat

    return Tree(
        children_left=children_left,
        children_right=children_right,
        feature=feature,
        threshold=threshold,
        impurity=np.array(impurity, dtype=np.float64),
        n_node_samples=np.array(n_node_samples, dtype=np.intp),
        weighted_n_node_samples=np.array(weighted_n_node_samples, dtype=np.float64),
        value=np.array(value, dtype=np.float64).reshape(node_count, n_classes),
        n_candidates=n_candidates,
        n_feature_candidates=n_feature_candidates,
        max_depth=max_depth_seen,
        n_features=X.shape[1],
        node_count=node_count,
    )

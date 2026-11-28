"""Text rendering of a fitted tree, in the format of ``sklearn.tree.export_text``."""

from numbers import Integral

import numpy as np
from sklearn.utils.validation import check_is_fitted

from gwtree._tree import TREE_LEAF


def export_text(decision_tree, feature_names=None, decimals=2):
    """Rules of a fitted ``DecisionTreeClassifier`` as indented text.

    Same output as ``sklearn.tree.export_text(..., max_depth=<large>)`` with default
    spacing, except that the whole tree is printed (sklearn truncates below depth 10) and
    a single-class tree prints its label (sklearn prints the index 0).

    Parameters
    ----------
    decision_tree : DecisionTreeClassifier
        A fitted gwtree classifier.
    feature_names : sequence of str, optional
        One name per feature; defaults to ``feature_0``, ``feature_1``, ...
    decimals : int, default=2
        Decimals shown in the thresholds.
    """
    check_is_fitted(decision_tree)
    if isinstance(decimals, bool) or not isinstance(decimals, Integral) or decimals < 0:
        raise ValueError(f"decimals must be an int >= 0, got {decimals!r}.")
    tree = decision_tree.tree_
    n_features = decision_tree.n_features_in_
    if feature_names is None:
        feature_names = [f"feature_{i}" for i in range(n_features)]
    feature_names = list(feature_names)
    if len(feature_names) != n_features:
        raise ValueError(
            f"feature_names must contain {n_features} elements, got {len(feature_names)}"
        )

    lines = []
    # Explicit stack instead of recursion; children are pushed in reverse so the left
    # branch is written first. A "close" entry writes the "> threshold" line between them.
    stack = [("node", 0, 1)]
    while stack:
        kind, node, depth = stack.pop()
        indent = ("|" + " " * 3) * depth
        indent = indent[:-3] + "-" * 3
        if kind == "right":
            name = feature_names[tree.feature[node]]
            lines.append(f"{indent} {name} >  {tree.threshold[node]:.{decimals}f}")
            stack.append(("node", tree.children_right[node], depth + 1))
        elif tree.children_left[node] == TREE_LEAF:
            label = decision_tree.classes_[np.argmax(tree.value[node])]
            lines.append(f"{indent} class: {label}")
        else:
            name = feature_names[tree.feature[node]]
            lines.append(f"{indent} {name} <= {tree.threshold[node]:.{decimals}f}")
            stack.append(("right", node, depth))
            stack.append(("node", tree.children_left[node], depth + 1))
    return "".join(line + "\n" for line in lines)

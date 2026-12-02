"""Decision trees that sample each split with probability weighted by its impurity gain."""

from importlib.metadata import version

from gwtree._selector import BestSplitSelector, GainWeightedSelector, SplitSelector
from gwtree.classifier import DecisionTreeClassifier
from gwtree.export import export_text

__all__ = [
    "BestSplitSelector",
    "DecisionTreeClassifier",
    "GainWeightedSelector",
    "SplitSelector",
    "export_text",
]

__version__ = version("gain-weighted-trees")

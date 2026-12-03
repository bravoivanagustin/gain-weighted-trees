"""Decision trees that sample each split with probability weighted by its impurity gain."""

from importlib.metadata import version

from gwtree._selector import (
    BestSplitSelector,
    DietterichSelector,
    GainWeightedSelector,
    MultinomialSelector,
    SplitSelector,
)
from gwtree.classifier import DecisionTreeClassifier
from gwtree.export import export_text
from gwtree.forest import RandomForestClassifier

__all__ = [
    "BestSplitSelector",
    "DecisionTreeClassifier",
    "DietterichSelector",
    "GainWeightedSelector",
    "MultinomialSelector",
    "RandomForestClassifier",
    "SplitSelector",
    "export_text",
]

__version__ = version("gain-weighted-trees")

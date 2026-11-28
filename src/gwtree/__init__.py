"""Decision trees that sample each split with probability weighted by its impurity gain."""

from importlib.metadata import version

from gwtree._selector import BestSplitSelector, SplitSelector
from gwtree.classifier import DecisionTreeClassifier

__all__ = ["BestSplitSelector", "DecisionTreeClassifier", "SplitSelector"]

__version__ = version("gain-weighted-trees")

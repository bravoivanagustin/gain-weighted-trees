"""CART decision tree classifier with a pluggable split selector (spec 01, §2)."""

from math import ceil
from numbers import Integral, Real

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils._param_validation import HasMethods, Interval, RealNotInt, StrOptions
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted, validate_data

from gwtree._selector import BestSplitSelector
from gwtree._tree import TREE_LEAF, build_tree


class DecisionTreeClassifier(ClassifierMixin, BaseEstimator):
    """CART classification tree (Gini) whose split choice is delegated to a selector.

    With the default ``BestSplitSelector`` every node takes a split of maximum gain and
    stops by the same rules as ``sklearn.tree.DecisionTreeClassifier(criterion="gini")``.

    Parameters
    ----------
    max_depth : int or None, default=None
    min_samples_split : int or float, default=2
        A float is a fraction of ``X.shape[0]``, rows with zero weight included.
    min_samples_leaf : int or float, default=1
        Counts rows, not weight. A float is a fraction as above.
    min_impurity_decrease : float, default=0.0
    max_features : int, float, {"sqrt", "log2"} or None, default=None
    random_state : int, numpy.random.Generator or None, default=None
        Seeds the single generator used for the whole fit. With an int, every fit is
        bit-identical. A Generator is used as given and each fit advances it, like a
        ``RandomState`` instance in sklearn.
    selector : SplitSelector or None, default=None
        Chooses the split of each node among all candidates; ``None`` means
        ``BestSplitSelector()``.
        It should be stateless: the same instance is used for every fit, and all its
        randomness must come from the ``rng`` passed to ``select``.
    """

    # Subset of sklearn's DecisionTreeClassifier._parameter_constraints (``_classes.py``),
    # plus the selector and a numpy Generator as random_state.
    _parameter_constraints: dict = {
        "max_depth": [Interval(Integral, 1, None, closed="left"), None],
        "min_samples_split": [
            Interval(Integral, 2, None, closed="left"),
            Interval(RealNotInt, 0.0, 1.0, closed="right"),
        ],
        "min_samples_leaf": [
            Interval(Integral, 1, None, closed="left"),
            Interval(RealNotInt, 0.0, 1.0, closed="neither"),
        ],
        "min_impurity_decrease": [Interval(Real, 0.0, None, closed="left")],
        "max_features": [
            Interval(Integral, 1, None, closed="left"),
            Interval(RealNotInt, 0.0, 1.0, closed="right"),
            StrOptions({"sqrt", "log2"}),
            None,
        ],
        "random_state": [Interval(Integral, 0, None, closed="left"), np.random.Generator, None],
        "selector": [HasMethods(["select"]), None],
    }

    def __init__(
        self,
        *,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        min_impurity_decrease=0.0,
        max_features=None,
        random_state=None,
        selector=None,
    ):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.min_impurity_decrease = min_impurity_decrease
        self.max_features = max_features
        self.random_state = random_state
        self.selector = selector

    def fit(self, X, y, sample_weight=None):
        """Build the tree. ``sample_weight`` must hold non-negative integers."""
        self._validate_params()
        X, y = validate_data(self, X, y, dtype=np.float32, order="C")
        check_classification_targets(y)
        self.classes_, y_encoded = np.unique(y, return_inverse=True)
        self.n_classes_ = len(self.classes_)
        n_samples = X.shape[0]
        w = _check_integer_sample_weight(sample_weight, n_samples)

        # Fractions resolve against X.shape[0], zero-weight rows included (``_classes.py``).
        if isinstance(self.min_samples_leaf, Integral):
            min_samples_leaf = self.min_samples_leaf
        else:
            min_samples_leaf = ceil(self.min_samples_leaf * n_samples)
        if isinstance(self.min_samples_split, Integral):
            min_samples_split = self.min_samples_split
        else:
            min_samples_split = max(2, ceil(self.min_samples_split * n_samples))
        min_samples_split = max(min_samples_split, 2 * min_samples_leaf)

        selector = BestSplitSelector() if self.selector is None else self.selector
        # Selectors with parameters check them here, once, even if the root ends up a leaf
        # (spec 02, §2). The protocol does not require the method.
        if callable(getattr(selector, "validate", None)):
            selector.validate()

        self.tree_ = build_tree(
            X,
            y_encoded.reshape(-1).astype(np.intp),
            w,
            n_classes=self.n_classes_,
            max_depth=self.max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            min_impurity_decrease=self.min_impurity_decrease,
            max_features=self._resolve_max_features(),
            selector=selector,
            rng=np.random.default_rng(self.random_state),
        )
        return self

    def _resolve_max_features(self):
        d = self.n_features_in_
        if self.max_features is None:
            return d
        if self.max_features == "sqrt":
            return max(1, int(np.sqrt(d)))
        if self.max_features == "log2":
            return max(1, int(np.log2(d)))
        if isinstance(self.max_features, Integral):
            if self.max_features > d:
                raise ValueError(
                    f"max_features must be in (0, n_features={d}], got {self.max_features}."
                )
            return self.max_features
        return max(1, int(self.max_features * d))

    def _validate_X_predict(self, X):
        check_is_fitted(self)
        return validate_data(self, X, dtype=np.float32, order="C", reset=False)

    def apply(self, X):
        """Id of the leaf each sample ends in."""
        X = self._validate_X_predict(X)  # checks the fit before tree_ is read
        return self.tree_.apply(X)

    def predict_proba(self, X):
        """Weighted class fractions of each sample's leaf, columns in ``classes_`` order."""
        leaves = self.apply(X)  # checks the fit before tree_ is read
        return self.tree_.value[leaves]

    def predict(self, X):
        """Most likely class; ties go to the first class in ``classes_``, as in sklearn."""
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]

    @property
    def feature_importances_(self):
        """Normalized total Gini decrease brought by each feature (spec §5.6)."""
        check_is_fitted(self)
        return self.tree_.compute_feature_importances()

    def get_depth(self):
        check_is_fitted(self)
        return self.tree_.max_depth

    def get_n_leaves(self):
        check_is_fitted(self)
        return int(np.sum(self.tree_.children_left == TREE_LEAF))


def _check_integer_sample_weight(sample_weight, n_samples):
    """Non-negative integer weights as float64, with a positive total (decision 0002)."""
    if sample_weight is None:
        return np.ones(n_samples, dtype=np.float64)
    w = np.asarray(sample_weight, dtype=np.float64)
    if w.ndim != 1 or w.shape[0] != n_samples:
        raise ValueError(f"sample_weight must have shape ({n_samples},), got {w.shape}.")
    if not np.all(np.isfinite(w)):
        raise ValueError("sample_weight must be finite.")
    if np.any(w < 0) or np.any(w != np.floor(w)):
        raise ValueError(
            "sample_weight must hold non-negative integers (bootstrap counts); "
            "non-integer weights are not supported."
        )
    if w.sum() <= 0:
        raise ValueError("sample_weight must have at least one positive value.")
    return w

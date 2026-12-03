"""Random forest of gwtree trees: bootstrap as weights + max_features + selector (spec 03)."""

from numbers import Integral

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils._param_validation import Interval
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted, validate_data

from gwtree.classifier import DecisionTreeClassifier

_TREE_PARAMS = (
    "max_depth",
    "min_samples_split",
    "min_samples_leaf",
    "min_impurity_decrease",
    "max_features",
    "selector",
)


class RandomForestClassifier(ClassifierMixin, BaseEstimator):
    """Bagged ``gwtree`` trees whose splits are chosen by a pluggable selector.

    With the default ``BestSplitSelector`` it is Breiman's random forest, built like
    ``sklearn.ensemble.RandomForestClassifier``: each tree gets the bootstrap as integer
    sample weights, never as repeated rows (decision 0002).

    Parameters
    ----------
    n_estimators : int, default=100
    max_depth, min_samples_split, min_samples_leaf, min_impurity_decrease
        Passed to every tree; see ``DecisionTreeClassifier``.
    max_features : int, float, {"sqrt", "log2"} or None, default="sqrt"
        ``"sqrt"`` is ``max(1, int(sqrt(d)))`` (floor), as in sklearn.
    bootstrap : bool, default=True
    random_state : int, numpy.random.Generator or None, default=None
        ``np.random.default_rng(random_state)`` spawns one child generator per tree
        (decision 0017). Each child draws its tree's bootstrap first and is then the tree's
        ``random_state``, so the same seed gives the same bootstraps whatever the selector
        or ``max_features``, and tree t does not depend on ``n_estimators``. A Generator
        is spawned from as given: each fit advances its spawn counter (successive fits
        differ, deep copies give the same forest), not its stream of numbers.
        The stored trees keep their child as ``random_state``, already consumed; to refit
        tree t by hand, spawn again (see ``tests/test_forest.py``).
    selector : SplitSelector or None, default=None
        Shared by all trees; ``None`` means ``BestSplitSelector()``.
    """

    _parameter_constraints: dict = {
        **{
            name: DecisionTreeClassifier._parameter_constraints[name]
            for name in (*_TREE_PARAMS, "random_state")
        },
        "n_estimators": [Interval(Integral, 1, None, closed="left")],
        "bootstrap": ["boolean"],
    }

    def __init__(
        self,
        n_estimators=100,
        *,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        min_impurity_decrease=0.0,
        max_features="sqrt",
        bootstrap=True,
        random_state=None,
        selector=None,
    ):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.min_impurity_decrease = min_impurity_decrease
        self.max_features = max_features
        self.bootstrap = bootstrap
        self.random_state = random_state
        self.selector = selector

    def fit(self, X, y):
        """Fit ``n_estimators`` trees, each on its own bootstrap passed as weights.

        Fitted attributes are set only after every tree is built, so a fit that fails
        leaves the forest unfitted rather than half built.
        """
        self.__dict__.pop("estimators_", None)
        self._validate_params()
        X, y = validate_data(self, X, y, dtype=np.float32, order="C")
        check_classification_targets(y)
        classes, y_encoded = np.unique(y, return_inverse=True)
        y_encoded = y_encoded.reshape(-1).astype(np.intp)
        if callable(getattr(self.selector, "validate", None)):
            self.selector.validate()

        n_samples = X.shape[0]
        tree_params = {name: getattr(self, name) for name in _TREE_PARAMS}
        estimators = []
        for child in np.random.default_rng(self.random_state).spawn(self.n_estimators):
            if self.bootstrap:
                # First draw from the child, with a fixed consumption (decision 0017).
                indices = child.integers(0, n_samples, size=n_samples)
                weight = np.bincount(indices, minlength=n_samples).astype(np.float64)
            else:
                weight = None
            tree = DecisionTreeClassifier(**tree_params, random_state=child)
            # All rows and the encoded y, as sklearn's _parallel_build_trees: every tree
            # has classes_ == arange(n_classes_) even if its bootstrap misses a class.
            estimators.append(tree.fit(X, y_encoded, sample_weight=weight))
        self.classes_, self.n_classes_ = classes, len(classes)
        self.estimators_ = estimators
        return self

    def tree_proba(self, X):
        """Class probabilities of every tree, float64 of shape (n_estimators, n, n_classes)."""
        X = self._validate_X_predict(X)
        out = np.empty((len(self.estimators_), X.shape[0], self.n_classes_))
        for t, tree in enumerate(self.estimators_):
            out[t] = tree.tree_.value[tree.tree_.apply(X)]
        return out

    def predict_proba(self, X):
        """Mean of the trees' probabilities, columns in ``classes_`` order.

        Summed tree by tree and divided by M, as sklearn's ``predict_proba``, in O(n·C)
        memory. Equal to ``tree_proba(X).mean(axis=0)`` up to rounding; the analysis of
        decision 0016 works on ``tree_proba``.
        """
        X = self._validate_X_predict(X)
        proba = np.zeros((X.shape[0], self.n_classes_))
        for tree in self.estimators_:
            proba += tree.tree_.value[tree.tree_.apply(X)]
        proba /= len(self.estimators_)
        return proba

    def _validate_X_predict(self, X):
        check_is_fitted(self, "estimators_")
        return validate_data(self, X, dtype=np.float32, order="C", reset=False)

    def predict(self, X):
        """Most likely class; ties go to the first class in ``classes_``, as in sklearn."""
        proba = self.predict_proba(X)  # checks the fit before classes_ is read
        return self.classes_[np.argmax(proba, axis=1)]

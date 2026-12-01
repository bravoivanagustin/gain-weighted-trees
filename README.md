# gain-weighted-trees

[![CI](https://github.com/bravoivanagustin/gain-weighted-trees/actions/workflows/ci.yml/badge.svg)](https://github.com/bravoivanagustin/gain-weighted-trees/actions/workflows/ci.yml)

This project aims to reduce the variance of random forests by changing how each tree chooses its splits. Instead of always taking the split with the highest impurity gain, each node samples a split with probability weighted by its gain (for example `p ∝ gain^α`): α → ∞ recovers CART, and α = 0 samples uniformly among the splits with positive gain. The goal is to lower the correlation between trees without raising the error of each tree too much, and to measure both effects against Random Forest, Extremely Randomized Trees and Dietterich's random split selection.

The first step, done, is a CART decision tree written in NumPy and checked node by node against scikit-learn. Its split choice is delegated to a pluggable *selector*, which is where the gain-weighted sampling will go next.

## Installation

```bash
git clone https://github.com/bravoivanagustin/gain-weighted-trees.git
cd gain-weighted-trees
uv sync
```

## Usage

`gwtree.DecisionTreeClassifier` follows the scikit-learn estimator API:

```python
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

from gwtree import DecisionTreeClassifier, export_text

X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, random_state=0)

clf = DecisionTreeClassifier(max_depth=3, random_state=0).fit(X_train, y_train)
clf.score(X_test, y_test)  # 0.916
clf.feature_importances_
print(export_text(clf))
```

It supports `max_depth`, `min_samples_split`, `min_samples_leaf`, `min_impurity_decrease`, `max_features`, `random_state` (an int or a `numpy.random.Generator`) and integer `sample_weight`. The `selector` parameter takes any object with a `select(candidates, rng)` method. The default, `BestSplitSelector`, is CART: it receives every candidate split of a node with its gain and picks a split of maximum gain.

## Equivalence with scikit-learn

`tests/test_equivalence_sklearn.py` checks the tree against `sklearn.tree.DecisionTreeClassifier` 1.8 (Gini) in three layers, over a grid of 72 combinations of `max_depth`, `min_samples_split`, `min_samples_leaf` and `min_impurity_decrease`, with and without bootstrap weights:

| Layer | Data | What must match | Tests |
|---|---|---|---|
| 1 | Synthetic, one feature | The whole tree, field by field: structure, thresholds, impurities, sample counts, `value`, `feature_importances_` and `predict_proba` | 2592 |
| 2 | Synthetic and iris, breast_cancer, wine | Every node, independently: an internal node takes a split of maximum gain (checked with a scikit-learn stump on the node's samples) and a leaf stops by the same rule as scikit-learn | 867 |
| 3 | iris, breast_cancer, wine with `max_features="sqrt"` | Test accuracy in distribution: paired difference over 30 seeds within 3 standard errors | 3 |

With several features, trees can differ from scikit-learn's only where splits are tied (see below), which is why layer 2 checks each node rather than the whole tree.

## Performance

`uv run python benchmarks/bench_fit.py` prints the median of 5 runs for each case. The ranges below are over 5 such runs on 2026-12-01 (commit `59f8e3c`; Python 3.13, NumPy 2.5, scikit-learn 1.8, a shared aarch64 VM with 2 cores, so timings are noisy):

| Case | gwtree | scikit-learn | Target |
|---|---|---|---|
| `fit` breast_cancer (569×30) | 0.07–0.17 s | 0.008–0.013 s | < 0.2 s |
| `fit` `make_classification(10_000, 20)` | 1.6–2.4 s | 0.25–0.57 s | < 5 s |
| `predict` 100,000 rows | 0.03–0.06 s | 0.009–0.016 s | < 0.5 s |

The tree is pure NumPy and roughly 3–14× slower than scikit-learn's Cython. The splitter returns every candidate split of a node, not only the best one, because the gain-weighted selectors need all of them.

## Development

```bash
uv run pytest
uv run ruff check . && uv run ruff format --check .
uv run python benchmarks/bench_fit.py
```

## Known differences from scikit-learn

The tree is designed to differ from `sklearn.tree.DecisionTreeClassifier` in these points:

- **Tie-breaking between features.** When several features give the same maximum gain, the split is chosen by this package's own random feature order, not scikit-learn's. Any tied split is a valid CART split, so trees can differ from scikit-learn's at those nodes.
- **Sample weights.** `sample_weight` must be non-negative integers, which is what bootstrap resampling produces. With integer weights the weighted class counts are exact, so ties between splits are resolved exactly as in scikit-learn.
- **`export_text`.** The whole tree is printed, while scikit-learn's version truncates below depth 10 by default, and a single-class tree prints its label where scikit-learn prints the index `0`. Otherwise the output is identical.
- **Missing values.** `NaN` in `X` raises `ValueError`; scikit-learn routes missing values to a learned child. Supporting them would add a second choice per split that the gain-weighted sampling would also have to weight.

## License

MIT. See [LICENSE](LICENSE).

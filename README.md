# gain-weighted-trees

[![CI](https://github.com/bravoivanagustin/gain-weighted-trees/actions/workflows/ci.yml/badge.svg)](https://github.com/bravoivanagustin/gain-weighted-trees/actions/workflows/ci.yml)

This project aims to reduce the variance of random forests by changing how each tree chooses its splits. Instead of always taking the split with the highest impurity gain, each node samples a split with probability weighted by its gain: a softmax over the gains, normalized by the node's best gain, with a temperature `T` and optional top-k and top-p truncation. `T = 0` recovers CART, and a large `T` samples uniformly among the splits with positive gain. The goal is to lower the correlation between trees without raising the error of each tree too much, and to measure both effects against Random Forest, Extremely Randomized Trees, Dietterich's random split selection and Multinomial Random Forest.

Done so far:

1. A CART decision tree written in NumPy and checked node by node against scikit-learn. Its split choice is delegated to a pluggable *selector*.
2. The selectors: `GainWeightedSelector` and the two published methods it is compared with, `DietterichSelector` and `MultinomialSelector`.
3. A random forest built from those trees (bootstrap, `max_features` and a selector), checked against scikit-learn's `RandomForestClassifier`.

Next are the experiments.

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

### Selectors

| Selector | Chooses a split | Exactly CART when |
|---|---|---|
| `BestSplitSelector()` | of maximum gain (default) | always |
| `GainWeightedSelector(temperature, top_k=None, top_p=None, scale="max")` | with probability `softmax(score / temperature)`, where `score = gain / max gain` (`scale="max"`) or `node weight fraction × gain` (`scale="weight"`), then truncated to the `top_k` best and to the smallest set reaching `top_p` | `temperature=0` |
| `DietterichSelector(k=20)` | uniformly among the `k` splits of highest gain ([Dietterich, 2000](https://doi.org/10.1023/A:1007607513941)) | `k=1` |
| `MultinomialSelector(b1=10, b2=10)` | in two stages, first the feature and then the threshold, each with a softmax over min-max normalized gains ([Bai et al., 2022](https://doi.org/10.1016/j.patcog.2021.108331)) | never (large `b` splits ties at random) |

Every split is a candidate on its own (a feature with many thresholds offers many candidates), splits with zero gain are not sampled while some split has positive gain (except in `MultinomialSelector`, as in the original), and a node where every gain is zero is split as CART does. Each random selector also has `probabilities(candidates)`, the exact distribution it samples from.

```python
from gwtree import DecisionTreeClassifier, GainWeightedSelector

selector = GainWeightedSelector(temperature=0.03, top_p=0.9)
clf = DecisionTreeClassifier(selector=selector, max_features="sqrt", random_state=0)
clf.fit(X_train, y_train)
clf.tree_.n_candidates  # per node: candidate splits found (-1 in leaves)
```

The fitted tree also records, for every internal node, how many candidate splits there were (`tree_.n_candidates`) and how many of them belonged to the chosen feature (`tree_.n_feature_candidates`).

### Forest

`gwtree.RandomForestClassifier` builds its trees like scikit-learn's: each tree gets a bootstrap sample as integer sample weights and draws `max_features` features per node. Any selector can be plugged in, and `tree_proba` returns every tree's probabilities, which is what the variance and correlation measurements need.

```python
from gwtree import GainWeightedSelector, RandomForestClassifier

forest = RandomForestClassifier(
    n_estimators=100, selector=GainWeightedSelector(temperature=0.03), random_state=0
)
forest.fit(X_train, y_train)
forest.predict_proba(X_test)  # mean of the trees, shape (n, n_classes)
forest.tree_proba(X_test)  # every tree, shape (n_estimators, n, n_classes)
```

With the default `BestSplitSelector` (or `temperature=0`) it is Breiman's random forest. Each tree gets its own random generator, spawned from `random_state`, and draws its bootstrap from it first. So the same seed gives every selector the same bootstrap samples, and the first trees of a forest do not depend on `n_estimators`.

Where the reimplementations of Dietterich's and Bai et al.'s methods differ from the originals, and why, is in [`docs/decisions/0013`](docs/decisions/0013-fidelidad-de-dietterich-y-multinomial-rf.md) (in Spanish).

## Equivalence with scikit-learn

`tests/test_equivalence_sklearn.py` checks the tree against `sklearn.tree.DecisionTreeClassifier` 1.8 (Gini) in three layers, over a grid of 72 combinations of `max_depth`, `min_samples_split`, `min_samples_leaf` and `min_impurity_decrease`, with and without bootstrap weights:

| Layer | Data | What must match | Tests |
|---|---|---|---|
| 1 | Synthetic, one feature | The whole tree, field by field: structure, thresholds, impurities, sample counts, `value`, `feature_importances_` and `predict_proba` | 2592 |
| 2 | Synthetic and iris, breast_cancer, wine | Every node, independently: an internal node takes a split of maximum gain (checked with a scikit-learn stump on the node's samples) and a leaf stops by the same rule as scikit-learn | 867 |
| 3 | iris, breast_cancer, wine with `max_features="sqrt"` | Test accuracy in distribution: paired difference over 30 seeds within 3 standard errors | 3 |

With several features, trees can differ from scikit-learn's only where splits are tied (see below), which is why layer 2 checks each node rather than the whole tree.

`tests/test_forest_vs_sklearn.py` checks the forest. Each of its trees passes layers 1 and 2 against a scikit-learn tree fitted on the same bootstrap weights. With `temperature=0` the forest matches `sklearn.ensemble.RandomForestClassifier` in distribution: paired differences over 30 seeds, on iris, breast_cancer, wine and a synthetic dataset, in forest accuracy and Brier score, in each tree's Brier score, depth and leaves, and in the variance and tree correlation measured as in the experiments. Each difference is bounded with a Bonferroni correction over the 92 comparisons. These controls take about 20 minutes and run with `uv run pytest -m control`.

## Performance

`uv run python benchmarks/bench_fit.py` prints the median of 5 runs for each case. The ranges below are over 5 such runs on 2026-12-01 (commit `59f8e3c`; Python 3.13, NumPy 2.5, scikit-learn 1.8, a shared aarch64 VM with 2 cores, so timings are noisy):

| Case | gwtree | scikit-learn | Target |
|---|---|---|---|
| `fit` breast_cancer (569×30) | 0.07–0.17 s | 0.008–0.013 s | < 0.2 s |
| `fit` `make_classification(10_000, 20)` | 1.6–2.4 s | 0.25–0.57 s | < 5 s |
| `predict` 100,000 rows | 0.03–0.06 s | 0.009–0.016 s | < 0.5 s |
| `fit` forest of 100 trees, `max_features=5`, `make_classification(1700, 20)` (2026-12-03, one run) | 8.0 s | 0.56 s (`n_jobs=1`) | < 10 s |

The tree is pure NumPy and roughly 3–14× slower than scikit-learn's Cython. The splitter returns every candidate split of a node, not only the best one, because the gain-weighted selectors need all of them.

The benchmark also fits `make_classification(10_000, 20)` with each selector and times the calls to `select`. Random selectors grow larger trees (with `temperature=1` the sampling is nearly uniform), so their whole fit takes longer; what the selector itself costs is the overhead on the same tree, `fit / (fit − time in select)`, with a target of < 1.5× for `GainWeightedSelector`. On 2026-12-03, worst of seeds 0, 1 and 2:

| Selector | `fit` (median) | Time in `select` | Overhead |
|---|---|---|---|
| `BestSplitSelector()` | 1.6 s | 0.4 % | 1.00× |
| `GainWeightedSelector(temperature=1.0, top_p=0.9)` | 8.7 s | 8.8 % | 1.10× |
| `DietterichSelector()` | 2.4 s | 8.3 % | 1.09× |
| `MultinomialSelector()` | 2.0 s | 5.1 % | 1.05× |

## Development

```bash
uv run pytest                 # ~1 min
uv run pytest -m control      # the forest against scikit-learn in distribution, ~20 min
uv run ruff check . && uv run ruff format --check .
uv run python benchmarks/bench_fit.py
```

## Known differences from scikit-learn

The tree is designed to differ from `sklearn.tree.DecisionTreeClassifier` in these points:

- **Tie-breaking between features.** When several features give the same maximum gain, the split is chosen by this package's own random feature order, not scikit-learn's. Any tied split is a valid CART split, so trees can differ from scikit-learn's at those nodes.
- **Sample weights.** `sample_weight` must be non-negative integers, which is what bootstrap resampling produces. With integer weights the weighted class counts are exact, so ties between splits are resolved exactly as in scikit-learn.
- **`export_text`.** The whole tree is printed, while scikit-learn's version truncates below depth 10 by default, and a single-class tree prints its label where scikit-learn prints the index `0`. Otherwise the output is identical.
- **Random numbers.** Bootstrap samples, feature draws and tie-breaks come from NumPy generators spawned per tree, not from scikit-learn's `RandomState` seeds, so a forest with the same `random_state` is a different draw from the same distribution.
- **Missing values.** `NaN` in `X` raises `ValueError`; scikit-learn routes missing values to a learned child. Supporting them would add a second choice per split that the gain-weighted sampling would also have to weight.

## License

MIT. See [LICENSE](LICENSE).

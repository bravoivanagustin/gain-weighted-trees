"""Fit and predict times against sklearn (spec 01, §8), a forest of 100 trees (spec 03,
§6) and the cost of each selector (spec 02, §7).

Prints the median of ``--repeats`` runs for each case (after one warm-up run), sklearn's
time and the target; then how much of each selector's fit is spent in ``select``
(spec 02, §7; decision 0014). Exits with status 1 if a target is missed, so it can gate a check.
``--quick`` shrinks the data to check that the script runs; targets are not evaluated then,
because they are defined for the sizes in §8.

    uv run python benchmarks/bench_fit.py
"""

import argparse
import platform
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import sklearn
from sklearn.datasets import load_breast_cancer, make_classification
from sklearn.ensemble import RandomForestClassifier as SkRandomForestClassifier
from sklearn.tree import DecisionTreeClassifier as SkDecisionTreeClassifier

from gwtree import (
    BestSplitSelector,
    DecisionTreeClassifier,
    DietterichSelector,
    GainWeightedSelector,
    MultinomialSelector,
    RandomForestClassifier,
)

# forest_rows: a training set of the experimental design (spec 03, §6).
FULL_SIZES = {"fit_rows": 10_000, "predict_rows": 100_000, "forest_rows": 1_700}
QUICK_SIZES = {"fit_rows": 500, "predict_rows": 1_000, "forest_rows": 300}


@dataclass
class Case:
    name: str
    target: float  # seconds, for our implementation, at the sizes in FULL_SIZES
    run_ours: Callable[[], object]
    run_sklearn: Callable[[], object]


def median_time(fn, repeats):
    fn()  # warm-up: lazy imports and first-touch memory stay out of the measurement
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)
    return float(np.median(times))


def build_cases(fit_rows, predict_rows, forest_rows):
    X_bc, y_bc = load_breast_cancer(return_X_y=True)
    X_mc, y_mc = make_classification(n_samples=fit_rows, n_features=20, random_state=0)
    X_pred, _ = make_classification(n_samples=predict_rows, n_features=20, random_state=1)

    X_f, y_f = make_classification(n_samples=forest_rows, n_features=20, random_state=2)
    ours_mc = DecisionTreeClassifier(random_state=0).fit(X_mc, y_mc)
    sk_mc = SkDecisionTreeClassifier(random_state=0).fit(X_mc, y_mc)

    return [
        Case(
            "fit breast_cancer (569x30)",
            0.2,
            lambda: DecisionTreeClassifier(random_state=0).fit(X_bc, y_bc),
            lambda: SkDecisionTreeClassifier(random_state=0).fit(X_bc, y_bc),
        ),
        Case(
            f"fit make_classification ({fit_rows}x20)",
            5.0,
            lambda: DecisionTreeClassifier(random_state=0).fit(X_mc, y_mc),
            lambda: SkDecisionTreeClassifier(random_state=0).fit(X_mc, y_mc),
        ),
        Case(
            f"predict {predict_rows} rows",
            0.5,
            lambda: ours_mc.predict(X_pred),
            lambda: sk_mc.predict(X_pred),
        ),
        Case(
            f"fit forest, 100 trees ({forest_rows}x20)",
            10.0,
            lambda: RandomForestClassifier(max_features=5, random_state=0).fit(X_f, y_f),
            lambda: SkRandomForestClassifier(max_features=5, n_jobs=1, random_state=0).fit(
                X_f, y_f
            ),
        ),
    ]


# Spec 02, §7 and decision 0014: the selector with a target, then the others (no target).
SELECTORS = [
    (GainWeightedSelector(temperature=1.0, top_p=0.9), 1.5),
    (DietterichSelector(), None),
    (MultinomialSelector(), None),
]
SELECTOR_SEEDS = (0, 1, 2)


class TimedSelector:
    """Delegates to ``selector`` and adds up the seconds spent in ``select``."""

    def __init__(self, selector):
        self.selector = selector
        self.seconds = 0.0

    def validate(self):
        if callable(getattr(self.selector, "validate", None)):
            self.selector.validate()

    def select(self, candidates, rng):
        start = time.perf_counter()
        k = self.selector.select(candidates, rng)
        self.seconds += time.perf_counter() - start
        return k


def selector_rows(fit_rows):
    """``(selector, fit seconds, select share, overhead, target)`` per selector, Best first.

    The overhead is ``fit / (fit - select)``: how much slower the fit is than it would be,
    on the same tree, with a selector that cost nothing. The worst of ``SELECTOR_SEEDS``.
    """
    X, y = make_classification(n_samples=fit_rows, n_features=20, random_state=0)
    DecisionTreeClassifier(random_state=0).fit(X, y)  # warm-up
    rows = []
    for selector, target in [(BestSplitSelector(), None), *SELECTORS]:
        fits, shares = [], []
        for seed in SELECTOR_SEEDS:
            timed = TimedSelector(selector)
            start = time.perf_counter()
            DecisionTreeClassifier(selector=timed, random_state=seed).fit(X, y)
            fits.append(time.perf_counter() - start)
            shares.append(timed.seconds / fits[-1])
        share = max(shares)
        rows.append((selector, float(np.median(fits)), share, 1 / (1 - share), target))
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description="Fit and predict times against sklearn.")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--quick", action="store_true", help="small data, no targets (smoke test)")
    args = parser.parse_args(argv)
    sizes = QUICK_SIZES if args.quick else FULL_SIZES

    print(
        f"python {platform.python_version()}, numpy {np.__version__}, "
        f"sklearn {sklearn.__version__}, {platform.machine()}, median of {args.repeats} runs"
    )
    header = f"{'case':<38} {'ours (s)':>10} {'sklearn (s)':>12} {'ratio':>8} {'target':>8}  ok"
    print(header)
    print("-" * len(header))
    all_ok = True
    for case in build_cases(**sizes):
        ours = median_time(case.run_ours, args.repeats)
        ref = median_time(case.run_sklearn, args.repeats)
        ratio = f"{ours / ref:.1f}x" if ref > 0 else "-"
        if args.quick:
            target, verdict = "-", "-"
        else:
            ok = ours < case.target
            all_ok &= ok
            target, verdict = f"{case.target:.1f}s", "yes" if ok else "NO"
        print(f"{case.name:<38} {ours:>10.4f} {ref:>12.4f} {ratio:>8} {target:>8}  {verdict}")

    print(f"\nfit make_classification ({sizes['fit_rows']}x20): cost of select, worst of seeds")
    print(f"{SELECTOR_SEEDS}; overhead = fit / (fit - time in select)")
    header = f"{'selector':<74} {'fit (s)':>8} {'select':>7} {'overhead':>9} {'target':>7}  ok"
    print(header)
    print("-" * len(header))
    for selector, fit, share, overhead, target in selector_rows(sizes["fit_rows"]):
        if args.quick or target is None:
            shown, verdict = "-", "-"
        else:
            ok = overhead < target
            all_ok &= ok
            shown, verdict = f"{target:.1f}x", "yes" if ok else "NO"
        name = repr(selector)
        print(f"{name:<74} {fit:>8.2f} {share:>7.1%} {overhead:>8.2f}x {shown:>7}  {verdict}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())

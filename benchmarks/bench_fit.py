"""Fit and predict times against sklearn (spec 01, §8).

Prints the median of ``--repeats`` runs for each case, sklearn's time and the target.
Exits with status 1 if a target is missed, so it can gate a check.

    uv run python benchmarks/bench_fit.py
"""

import argparse
import platform
import sys
import time
from dataclasses import dataclass

import numpy as np
import sklearn
from sklearn.datasets import load_breast_cancer, make_classification
from sklearn.tree import DecisionTreeClassifier as SkDecisionTreeClassifier

from gwtree import DecisionTreeClassifier


@dataclass
class Case:
    name: str
    target: float  # seconds, for our implementation
    run_ours: object  # () -> None
    run_sklearn: object


def median_time(fn, repeats):
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)
    return float(np.median(times))


def build_cases(predict_rows):
    X_bc, y_bc = load_breast_cancer(return_X_y=True)
    X_mc, y_mc = make_classification(n_samples=10_000, n_features=20, random_state=0)
    X_pred, _ = make_classification(n_samples=predict_rows, n_features=20, random_state=1)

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
            "fit make_classification (10000x20)",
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
    ]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--predict-rows", type=int, default=100_000)
    args = parser.parse_args(argv)

    print(
        f"python {platform.python_version()}, numpy {np.__version__}, "
        f"sklearn {sklearn.__version__}, {platform.machine()}, median of {args.repeats} runs"
    )
    header = f"{'case':<38} {'ours (s)':>10} {'sklearn (s)':>12} {'ratio':>8} {'target':>8}  ok"
    print(header)
    print("-" * len(header))
    all_ok = True
    for case in build_cases(args.predict_rows):
        ours = median_time(case.run_ours, args.repeats)
        ref = median_time(case.run_sklearn, args.repeats)
        ok = ours < case.target
        all_ok &= ok
        print(
            f"{case.name:<38} {ours:>10.3f} {ref:>12.4f} {ours / ref:>7.0f}x "
            f"{case.target:>7.1f}s  {'yes' if ok else 'NO'}"
        )
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())

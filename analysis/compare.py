#!/usr/bin/env python3
"""Score one system, or compare two on the same items, with resampling uncertainty.

Usage:
  compare.py PREDICTIONS.csv --truth COL --a COL [--b COL] [--group COL]
             [--metric accuracy|macro_f1|mae|qwk] [--n-boot 5000] [--n-perm 5000]
             [--seed 0] [--json]

PREDICTIONS.csv has one row per evaluated item: the gold label, each system's
prediction, and optionally a group column (student, question, prompt…).

- One system (--a only): metric with a percentile bootstrap CI.
- Two systems (--a and --b): each metric, the difference B − A with a paired
  bootstrap CI, and a paired permutation test (randomly swapping A/B
  predictions per unit) for H0: no difference.
- With --group, resampling and swapping happen at the group level, so items
  sharing a student or a question aren't treated as independent.

Works for non-decomposable metrics like QWK because every resample recomputes
the metric from scratch. Requires numpy (uv run --with numpy python compare.py …).
This file is copied into the project by experiment-design; the copy is part
of the frozen analysis plan, so changes to it are deviations.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys

try:
    import numpy as np
except ImportError:
    sys.exit("numpy is required: uv run --with numpy python compare.py ...")


# ---------------------------------------------------------------- metrics

def accuracy(y, p, labels):
    return float(np.mean(y == p))


def mae(y, p, labels):
    return float(np.mean(np.abs(y.astype(float) - p.astype(float))))


def macro_f1(y, p, labels):
    f1s = []
    for c in labels:
        tp = np.sum((p == c) & (y == c))
        fp = np.sum((p == c) & (y != c))
        fn = np.sum((p != c) & (y == c))
        denom = 2 * tp + fp + fn
        f1s.append(2 * tp / denom if denom else 0.0)
    return float(np.mean(f1s))


def qwk(y, p, labels):
    """Quadratic weighted kappa over the given ordered label set."""
    k = len(labels)
    idx = {v: i for i, v in enumerate(labels)}
    yi = np.array([idx[v] for v in y])
    pi = np.array([idx[v] for v in p])
    obs = np.zeros((k, k))
    np.add.at(obs, (yi, pi), 1)
    w = (np.subtract.outer(np.arange(k), np.arange(k)) ** 2) / max((k - 1) ** 2, 1)
    exp = np.outer(obs.sum(1), obs.sum(0)) / obs.sum()
    denom = (w * exp).sum()
    return float(1 - (w * obs).sum() / denom) if denom else 1.0


METRICS = {"accuracy": accuracy, "macro_f1": macro_f1, "mae": mae, "qwk": qwk}
LOWER_IS_BETTER = {"mae"}


# ---------------------------------------------------------------- data

def load(path, truth, a, b, group):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        sys.exit("empty predictions file")
    for col in filter(None, (truth, a, b, group)):
        if col not in rows[0]:
            sys.exit(f"column '{col}' not in {path}")

    def parse(v):
        try:
            x = float(v)
            return int(x) if x.is_integer() else x
        except ValueError:
            return v

    keep = [r for r in rows if all(r[c] != "" for c in filter(None, (truth, a, b)))]
    dropped = len(rows) - len(keep)
    col = lambda c: np.array([parse(r[c]) for r in keep], dtype=object)
    y, pa = col(truth), col(a)
    pb = col(b) if b else None
    groups = np.array([r[group] for r in keep]) if group else np.arange(len(keep)).astype(str)
    return y, pa, pb, groups, dropped


# ---------------------------------------------------------------- resampling

def unit_index(groups):
    """List of index arrays, one per resampling unit."""
    order = {}
    for i, g in enumerate(groups):
        order.setdefault(g, []).append(i)
    return [np.array(v) for v in order.values()]


def bootstrap(fn, units, rng, n_boot, *arrays):
    stats = []
    n = len(units)
    for _ in range(n_boot):
        pick = np.concatenate([units[j] for j in rng.integers(0, n, n)])
        stats.append(fn(*(arr[pick] for arr in arrays)))
    return np.array(stats)


def ci(stats, level=0.95):
    lo, hi = np.percentile(stats, [(1 - level) / 2 * 100, (1 + level) / 2 * 100])
    return float(lo), float(hi)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("predictions")
    ap.add_argument("--truth", required=True)
    ap.add_argument("--a", required=True)
    ap.add_argument("--b")
    ap.add_argument("--group")
    ap.add_argument("--metric", default="accuracy", choices=sorted(METRICS))
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--n-perm", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    y, pa, pb, groups, dropped = load(args.predictions, args.truth, args.a, args.b, args.group)
    values = set(y) | set(pa) | (set(pb) if pb is not None else set())
    try:
        labels = sorted(values)
    except TypeError:
        labels = sorted(values, key=str)
    m = METRICS[args.metric]
    metric = lambda yy, pp: m(yy, pp, labels)
    units = unit_index(groups)
    rng = np.random.default_rng(args.seed)

    out = {"metric": args.metric, "n_items": int(len(y)), "n_units": len(units),
           "unit": args.group or "item", "dropped_rows_with_missing": dropped,
           "seed": args.seed, "n_boot": args.n_boot, "labels": [str(l) for l in labels]}
    sa = bootstrap(metric, units, rng, args.n_boot, y, pa)
    out["a"] = {"name": args.a, "value": metric(y, pa), "ci95": ci(sa)}

    if pb is not None:
        sb = bootstrap(metric, units, rng, args.n_boot, y, pb)
        diff_fn = lambda yy, xa, xb: metric(yy, xb) - metric(yy, xa)
        sd = bootstrap(diff_fn, units, rng, args.n_boot, y, pa, pb)
        obs = diff_fn(y, pa, pb)
        # Paired permutation: swap A/B predictions for a random half of units.
        extreme = 0
        for _ in range(args.n_perm):
            swap = np.zeros(len(y), dtype=bool)
            for u, flip in zip(units, rng.random(len(units)) < 0.5):
                if flip:
                    swap[u] = True
            xa, xb = np.where(swap, pb, pa), np.where(swap, pa, pb)
            extreme += abs(diff_fn(y, xa, xb)) >= abs(obs) - 1e-12
        out["b"] = {"name": args.b, "value": metric(y, pb), "ci95": ci(sb)}
        out["diff_b_minus_a"] = {"value": obs, "ci95": ci(sd),
                                 "p_permutation": (extreme + 1) / (args.n_perm + 1),
                                 "n_perm": args.n_perm,
                                 "better_is": "lower" if args.metric in LOWER_IS_BETTER else "higher"}

    if args.json:
        print(json.dumps(out, indent=2))
        return 0
    f = lambda v: f"{v:.4f}"
    print(f"{args.metric} on {out['n_items']} items, resampling unit: {out['unit']} "
          f"({out['n_units']} units), seed {args.seed}")
    if dropped:
        print(f"WARNING: {dropped} rows dropped for missing values")
    for key in ("a", "b"):
        if key in out:
            r = out[key]
            print(f"  {r['name']}: {f(r['value'])}  95% CI [{f(r['ci95'][0])}, {f(r['ci95'][1])}]")
    if "diff_b_minus_a" in out:
        d = out["diff_b_minus_a"]
        print(f"  {args.b} − {args.a}: {f(d['value'])}  95% CI [{f(d['ci95'][0])}, "
              f"{f(d['ci95'][1])}]  permutation p = {d['p_permutation']:.4f}  "
              f"({d['better_is']} is better)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

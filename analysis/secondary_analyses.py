"""Planned exploratory analyses of 04-design.md (none enters a decision rule).

On the evaluation units, with the configurations G* and R* chosen as in H1.1:

- tree size (control (b) of H1.1): mean leaves of G* against R*, and r in the units where
  G* grows smaller trees, the only ones where control (b) applies;
- Kohavi-Wolpert 0-1 variance (R21): per test point, 1/2 (1 - sum_c P(c|x)^2) with P the
  fraction of the K forests that predict class c, averaged over the test set, for G* and R*;
- where the change of forest variance comes from: rho, sigma^2, tree error and forest Brier
  of G* relative to R* (secondary metrics of H1.1);
- Q3 by unit: Delta-rho of local maxima against the flat family, against d.

    uv run python analysis/secondary_analyses.py RUN_DIR            # e.g. runs/E010
"""

import sys
from pathlib import Path

import numpy as np
from compare_methods import (
    DELTA_ACC,
    MIN_OVERLAP_FRACTION,
    SYNTHETIC,
    choose,
    delta_rho,
    hl_ci,
    index,
    merge_values,
    one_sided_wilcoxon,
    read_rows,
    unit_fronts,
)
from scipy.stats import spearmanr

DECOMPOSITION = ("V_M", "rho", "sigma2", "v_L", "W", "tree_brier", "forest_brier")


def safe(label):  # the runner's file name for a configuration (experiments/mechanism.py)
    return label.replace("=", "").replace(":", "_")


def kw_variance(npz):
    proba = np.load(npz)["forest_proba"]  # (K, n_test, C)
    pred = proba.argmax(axis=2)
    C = proba.shape[2]
    freq = np.stack([(pred == c).mean(axis=0) for c in range(C)], axis=1)  # (n_test, C)
    return float(np.mean(0.5 * (1 - (freq**2).sum(axis=1))))


def main(run_dir):
    run_dir = Path(run_dir)
    rows = [r for p in sorted((run_dir / "summary").glob("*.csv")) for r in read_rows(p)]
    for r in rows:
        r["leaves"] = float(r["leaves"])
    units = index(rows)

    print("== Tree size and Kohavi-Wolpert variance, G* against R* (per dataset)")
    print(
        f"{'dataset':<34} {'G*':<24} {'R*':<6} {'leaves G/R':>12} {'r':>7} {'a pp':>6} {'KW r':>7}"
    )
    r, a, kw, smaller = {}, {}, {}, []
    parts = {k: {} for k in DECOMPOSITION}
    for name, unit in sorted(units.items()):
        gc, rc = choose(unit, "family"), choose(unit, "rf")
        g, f = unit[("family", gc)], unit[("rf", rc)]
        r[name] = g["V_M"] / f["V_M"] - 1
        for k in DECOMPOSITION:
            parts[k][name] = float(g[k]) / float(f[k]) - 1
        a[name] = g["forest_acc"] - f["forest_acc"]
        kg = kw_variance(run_dir / "stats" / name / "family" / f"{safe(gc)}.npz")
        kr = kw_variance(run_dir / "stats" / name / "rf" / f"{safe(rc)}.npz")
        kw[name] = kg / kr - 1 if kr > 0 else float("nan")
        ratio = g["leaves"] / f["leaves"]
        if ratio < 1:
            smaller.append(name)
        print(
            f"{name:<34} {gc:<24} {rc:<6} {ratio:>12.2f} {r[name]:>+7.3f} "
            f"{100 * a[name]:>+6.2f} {kw[name]:>+7.3f}"
        )
    print(f"\nG* grows smaller trees than R* in {len(smaller)} of {len(units)} datasets: {smaller}")
    if smaller:
        print(f"  r in those: {[round(r[n], 3) for n in smaller]}")
        rest = merge_values({n: v for n, v in r.items() if n not in smaller})
        rv = np.array(list(rest.values()))
        print(
            f"  H1.1 test without them ({len(rv)} units): p={one_sided_wilcoxon(rv):.4g}, "
            f"r HL={hl_ci(rv)[0]:+.3f} [{hl_ci(rv)[1]:+.3f}, {hl_ci(rv)[2]:+.3f}]"
        )
    kwv = np.array([v for v in merge_values(kw).values() if not np.isnan(v)])
    hl, lo, hi = hl_ci(kwv)
    print(
        f"KW 0-1 variance, G* relative to R* ({len(kwv)} units): HL {hl:+.3f} [{lo:+.3f}, {hi:+.3f}], "
        f"lower in {int(np.sum(kwv < 0))}; one-sided Wilcoxon p={one_sided_wilcoxon(kwv):.4g}"
    )

    print("\nWhere the change comes from, G* relative to R* (units; HL [95 % CI], units lower):")
    for k in DECOMPOSITION:
        v = np.array(list(merge_values(parts[k]).values()))
        hl, lo, hi = hl_ci(v)
        print(
            f"  {k:<13} HL {hl:+.3f} [{lo:+.3f}, {hi:+.3f}]  lower in {int(np.sum(v < 0))}/{len(v)}"
        )
    av = np.array(list(merge_values(a).values()))
    rv = np.array(list(merge_values(r).values()))
    print(f"(H1.1 joint wins r<0 and a>-delta: {int(np.sum((rv < 0) & (av > -DELTA_ACC)))})")

    if any(m == "local_maxima" for u in units.values() for m, _ in u):
        print("\n== Q3: local maxima minus flat Delta-rho against the number of attributes")
        d_of = {}
        for p in sorted(Path("experiments").glob("datasets.csv")):
            for line in p.read_text().splitlines()[1:]:
                f = line.split(",")
                d_of[f[1]] = int(f[4])
        d_of.update(twonorm=20, threenorm=20, ringnorm=20, waveform=21)
        xs, ys = [], []
        for name, unit in sorted(units.items()):
            fronts = unit_fronts(unit)
            d, frac = delta_rho(fronts["local_maxima"], [fronts["family"]])
            if np.isnan(d) or frac < MIN_OVERLAP_FRACTION:
                continue
            rel = d / np.mean([row["rho"] for (m, _), row in unit.items() if m == "family"])
            tag = " (synthetic)" if name in SYNTHETIC else ""
            print(f"{name + tag:<40} d={d_of[name]:>3}  dRho={d:+.5f} ({rel:+.1%})")
            xs.append(d_of[name])
            ys.append(rel)
        rho_s, p = spearmanr(xs, ys)
        print(f"Spearman(d, relative dRho) = {rho_s:+.2f} (p={p:.2f}, {len(xs)} datasets)")


if __name__ == "__main__":
    main(sys.argv[1])

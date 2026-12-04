"""Tests and verdicts of H1.1 and H1.2 (docs/project/04-design.md).

Reads one row per (unit, method, config) with the quantities of
``forest_decomposition.summarize`` and prints the configurations chosen on the
development units, the tests on the evaluation units and the verdict of each rule.

    uv run python analysis/compare_methods.py SUMMARY.csv
    uv run python analysis/compare_methods.py --self-test   # dry run, synthetic units

SUMMARY.csv columns: unit, split (dev | eval), method (rf | extratrees | dietterich |
multinomial | family), config, V_M, rho, tree_brier, forest_acc. Units listed in
MERGED are averaged into one before testing (03-data F06).
"""

import argparse
import csv
import sys
from collections import defaultdict

import numpy as np
from scipy.stats import wilcoxon

ALPHA = 0.05
DELTA_ACC = 0.005  # "same accuracy": 0.5 percentage points, as a fraction (decision 0019)
MIN_OVERLAP_UNITS = 16
MIN_OVERLAP_FRACTION = 0.10
GRID = 200
N_BOOT = 10_000
COMPETITORS = ("rf", "extratrees", "dietterich", "multinomial")
MERGED = {"mfeat": ("mfeat-karhunen", "mfeat-morphological")}
NUMERIC = ("V_M", "rho", "tree_brier", "forest_acc")


# ------------------------------------------------------------------ helpers


def read_rows(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for key in NUMERIC:
            r[key] = float(r[key])
    return rows


def merge_units(rows, merged=MERGED):
    """Average the units of each group in ``merged`` into one unit, per (method, config)."""
    member = {u: name for name, units in merged.items() for u in units}
    out, groups = [], defaultdict(list)
    for r in rows:
        if r["unit"] in member:
            groups[(member[r["unit"]], r["split"], r["method"], r["config"])].append(r)
        else:
            out.append(r)
    for (unit, split, method, config), rs in groups.items():
        row = {"unit": unit, "split": split, "method": method, "config": config}
        row.update({k: float(np.mean([r[k] for r in rs])) for k in NUMERIC})
        out.append(row)
    return out


def index(rows):
    """rows -> {unit: {(method, config): row}}"""
    out = defaultdict(dict)
    for r in rows:
        out[r["unit"]][(r["method"], r["config"])] = r
    return out


def hodges_lehmann(x):
    x = np.asarray(x, dtype=float)
    i, j = np.triu_indices(len(x))
    return float(np.median((x[i] + x[j]) / 2))


def hl_ci(x, seed=0, n_boot=N_BOOT):
    """Hodges-Lehmann estimate with a 95% percentile bootstrap CI over units."""
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(seed)
    boots = [hodges_lehmann(x[rng.integers(0, len(x), len(x))]) for _ in range(n_boot)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return hodges_lehmann(x), float(lo), float(hi)


def one_sided_wilcoxon(x):
    """p-value of the Wilcoxon signed-rank test for H1: x tends to be < 0."""
    x = np.asarray(x, dtype=float)
    if np.all(x == 0):
        return 1.0
    return float(wilcoxon(x, alternative="less").pvalue)


def holm(pvalues, alpha=ALPHA):
    """Holm step-down: {name: (threshold, rejected)}. Once a test is not rejected, no later
    one is, whatever its p-value."""
    order = sorted(pvalues, key=pvalues.get)
    out, rejecting = {}, True
    for i, name in enumerate(order):
        threshold = alpha / (len(order) - i)
        rejecting = rejecting and pvalues[name] < threshold
        out[name] = (threshold, rejecting)
    return out


# ------------------------------------------------------------------ H1.1


def select_configs(dev):
    """The same rule for RF and the family, on the development units.

    R_acc is the RF config with the best mean accuracy. For each method, the chosen config
    is the one that keeps accuracy within DELTA_ACC of R_acc in the most units, and among
    those, has the lowest median V_M / V_M(R_acc). Returns (R_acc, R*, G*).
    """
    units = list(index(dev).values())

    def configs(method):
        return sorted({c for u in units for (m, c) in u if m == method})

    r_acc = max(
        configs("rf"), key=lambda c: (np.mean([u[("rf", c)]["forest_acc"] for u in units]), c)
    )

    def choose(method):
        def score(c):
            kept = sum(
                u[(method, c)]["forest_acc"] - u[("rf", r_acc)]["forest_acc"] > -DELTA_ACC
                for u in units
            )
            ratio = np.median([u[(method, c)]["V_M"] / u[("rf", r_acc)]["V_M"] for u in units])
            return (kept, -ratio, c)

        return max(configs(method), key=score)

    return r_acc, choose("rf"), choose("family")


def test_h11(ev, rf_star, fam_star):
    units = list(index(ev).values())
    g = [u[("family", fam_star)] for u in units]
    r = [u[("rf", rf_star)] for u in units]
    ratio = np.array([a["V_M"] / b["V_M"] - 1 for a, b in zip(g, r, strict=True)])
    acc = np.array([a["forest_acc"] - b["forest_acc"] for a, b in zip(g, r, strict=True)])
    return {
        "n_units": len(ratio),
        "p": one_sided_wilcoxon(ratio),
        "r": hl_ci(ratio),
        "a": hl_ci(acc),
        "joint_wins": int(np.sum((ratio < 0) & (acc > -DELTA_ACC))),  # descriptive
    }


def verdict_h11(res, significant):
    """Direction only, no minimum effect (0019); accuracy within DELTA_ACC is "same"."""
    _, r_lo, _ = res["r"]
    _, a_lo, a_hi = res["a"]
    if a_hi < -DELTA_ACC or r_lo > 0:
        return "refuted"
    if significant and a_lo > -DELTA_ACC:
        return "supported"
    return "inconclusive"


# ------------------------------------------------------------------ H1.2


def pareto_front(points):
    """Non-dominated (error, rho) points, sorted by error (rho then strictly decreases)."""
    pts = sorted(points)
    front = []
    for e, rho in pts:
        if not front or rho < front[-1][1]:
            if front and e == front[-1][0]:
                front[-1] = (e, rho)
            else:
                front.append((e, rho))
    return np.array(front)


def curve_at(front, e):
    """The front's rho at errors ``e``, linear between points; NaN outside its range."""
    out = np.interp(e, front[:, 0], front[:, 1])
    out[(e < front[0, 0]) | (e > front[-1, 0])] = np.nan
    return out


def delta_rho(family, competitors):
    """Mean rho difference (family - pointwise min of competitors) over the shared range,
    and the shared range as a fraction of the family's. NaN if there is none."""
    lo_c = min(f[0, 0] for f in competitors)
    hi_c = max(f[-1, 0] for f in competitors)
    lo, hi = max(family[0, 0], lo_c), min(family[-1, 0], hi_c)
    span = family[-1, 0] - family[0, 0]
    if hi <= lo or span <= 0:
        return float("nan"), 0.0
    e = np.linspace(lo, hi, GRID)
    comp = np.nanmin(np.vstack([curve_at(f, e) for f in competitors]), axis=0)
    diff = curve_at(family, e) - comp
    ok = ~np.isnan(diff)
    if ok.sum() < 2:
        return float("nan"), 0.0
    value = float(np.trapezoid(diff[ok], e[ok]) / (e[ok][-1] - e[ok][0]))
    return value, (hi - lo) / span


def unit_fronts(unit):
    by_method = defaultdict(list)
    for (method, _), row in unit.items():
        by_method[method].append((row["tree_brier"], row["rho"]))
    return {m: pareto_front(p) for m, p in by_method.items()}


def test_h12(ev):
    deltas, per_comp, no_overlap = [], defaultdict(list), []
    for name, unit in index(ev).items():
        fronts = unit_fronts(unit)
        d, frac = delta_rho(fronts["family"], [fronts[c] for c in COMPETITORS])
        if np.isnan(d) or frac < MIN_OVERLAP_FRACTION:
            no_overlap.append(name)
        else:
            deltas.append(d)
        for c in COMPETITORS:
            dc, fc = delta_rho(fronts["family"], [fronts[c]])
            if not np.isnan(dc) and fc >= MIN_OVERLAP_FRACTION:
                per_comp[c].append(dc)
    deltas = np.array(deltas)
    return {
        "n_overlap": len(deltas),
        "no_overlap": no_overlap,
        "p": one_sided_wilcoxon(deltas) if len(deltas) else 1.0,
        "delta": hl_ci(deltas) if len(deltas) else (np.nan, np.nan, np.nan),
        "wins": int(np.sum(deltas < 0)),
        "per_competitor": {
            c: hodges_lehmann(v) if v else float("nan") for c, v in per_comp.items()
        },
    }


def verdict_h12(res, significant):
    """Direction only, no minimum effect (0019)."""
    _, lo, _ = res["delta"]
    pc = res["per_competitor"]
    if res["n_overlap"] and (
        lo > 0 or pc.get("extratrees", -1) >= 0 or pc.get("multinomial", -1) >= 0
    ):
        return "refuted"
    if res["n_overlap"] >= MIN_OVERLAP_UNITS and significant:
        return "supported"
    return "inconclusive"


# ------------------------------------------------------------------ report


def analyze(rows):
    rows = merge_units(rows)
    dev = [r for r in rows if r["split"] == "dev"]
    ev = [r for r in rows if r["split"] == "eval"]
    r_acc, rf_star, fam_star = select_configs(dev)
    h11, h12 = test_h11(ev, rf_star, fam_star), test_h12(ev)
    thresholds = holm({"H1.1": h11["p"], "H1.2": h12["p"]})
    return {
        "rf_acc": r_acc,
        "rf_star": rf_star,
        "family_star": fam_star,
        "H1.1": {
            **h11,
            "holm": thresholds["H1.1"],
            "verdict": verdict_h11(h11, thresholds["H1.1"][1]),
        },
        "H1.2": {
            **h12,
            "holm": thresholds["H1.2"],
            "verdict": verdict_h12(h12, thresholds["H1.2"][1]),
        },
    }


def report(out):
    h11, h12 = out["H1.1"], out["H1.2"]
    print(
        f"chosen on dev: most accurate RF {out['rf_acc']}; with the same rule, "
        f"RF {out['rf_star']} and family {out['family_star']}"
    )
    print(
        f"H1.1  units={h11['n_units']}  p={h11['p']:.4g} (Holm {h11['holm'][0]:.3g}, "
        f"{'rejects' if h11['holm'][1] else 'does not reject'})  "
        f"r HL={h11['r'][0]:+.3f} [{h11['r'][1]:+.3f}, {h11['r'][2]:+.3f}]  "
        f"acc HL={100 * h11['a'][0]:+.2f} pp [{100 * h11['a'][1]:+.2f}, {100 * h11['a'][2]:+.2f}]  "
        f"joint wins={h11['joint_wins']}  -> {h11['verdict'].upper()}"
    )
    d = h12["delta"]
    pc = ", ".join(f"{c} {v:+.3f}" for c, v in sorted(h12["per_competitor"].items()))
    print(
        f"H1.2  units with overlap={h12['n_overlap']} (without: {h12['no_overlap']})  "
        f"p={h12['p']:.4g} (Holm {h12['holm'][0]:.3g}, "
        f"{'rejects' if h12['holm'][1] else 'does not reject'})  "
        f"delta rho HL={d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}]  wins={h12['wins']}  "
        f"per competitor: {pc}  -> {h12['verdict'].upper()}"
    )


# ------------------------------------------------------------------ dry run


def fake_rows(rng, effect, acc_cost, unit_sd=0.0, n_dev=10, n_eval=23):
    """Synthetic summaries. All methods trace the same curve: rho falls and the variance
    falls with it as the tree error grows, while accuracy only drops past the 9th config.
    The family's curve sits ``effect`` lower in rho and costs ``acc_cost`` of accuracy, with
    unit-to-unit spread ``unit_sd`` on both."""
    rows = []
    units = [(f"dev{i}", "dev") for i in range(n_dev)]
    units += [(f"eval{i}", "eval") for i in range(n_eval - 2)]
    units += [("mfeat-karhunen", "eval"), ("mfeat-morphological", "eval")]
    for unit, split in units:
        base_acc, base_var = rng.uniform(0.7, 0.95), rng.uniform(0.01, 0.05)
        fam_shift = effect + rng.normal(0, unit_sd)
        fam_cost = acc_cost + rng.normal(0, unit_sd / 4)
        for method in COMPETITORS + ("family",):
            is_fam = method == "family"
            for j in range(12):
                e = 0.15 + 0.02 * j + rng.normal(0, 0.002)
                rho = max(0.05, 0.7 - 1.5 * (e - 0.15) + (fam_shift if is_fam else 0.0))
                acc = base_acc - 0.01 * max(0, j - 8) - (fam_cost if is_fam else 0.0)
                rows.append(
                    {
                        "unit": unit,
                        "split": split,
                        "method": method,
                        "config": f"c{j:02d}",
                        "V_M": base_var * rho / 0.5 * (1 + rng.normal(0, 0.01)),
                        "rho": rho + rng.normal(0, 0.002),
                        "tree_brier": e,
                        "forest_acc": acc + rng.normal(0, 0.001),
                    }
                )
    return rows


def self_test():
    rng = np.random.default_rng(0)
    # Acceptable verdicts per scenario. Without a minimum effect (0019), "no difference"
    # cannot refute H1.1; H1.2 is refuted there only if the noise puts the family at or
    # above ExtraTrees or Multinomial RF, so either verdict is right.
    expected = {
        "lower rho and variance, same accuracy": (-0.1, 0.0, {"supported"}, {"supported"}),
        "higher rho and variance": (0.1, 0.0, {"refuted"}, {"refuted"}),
        "no difference": (0.0, 0.0, {"inconclusive"}, {"refuted", "inconclusive"}),
        "lower variance, accuracy lost": (-0.1, 0.02, {"refuted"}, {"supported"}),
        # A real but small effect: detected or not, never refuted.
        "small effect, very noisy": (
            -0.02,
            0.004,
            {"supported", "inconclusive"},
            {"supported", "inconclusive"},
            0.08,
        ),
    }
    ok = True
    for label, (effect, cost, want11, want12, *sd) in expected.items():
        out = analyze(fake_rows(rng, effect, cost, *sd))
        got = (out["H1.1"]["verdict"], out["H1.2"]["verdict"])
        status = "ok" if got[0] in want11 and got[1] in want12 else "UNEXPECTED"
        ok &= status == "ok"
        want = f"{'|'.join(sorted(want11))}/{'|'.join(sorted(want12))}"
        print(f"--- {label}: expected {want}, got {got[0]}/{got[1]} [{status}]")
        report(out)
    return 0 if ok else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("summary", nargs="?", help="CSV of per-configuration summaries")
    parser.add_argument("--self-test", action="store_true", help="dry run on synthetic units")
    args = parser.parse_args(argv)
    if args.self_test:
        return self_test()
    if not args.summary:
        parser.error("give SUMMARY.csv or --self-test")
    report(analyze(read_rows(args.summary)))
    return 0


if __name__ == "__main__":
    sys.exit(main())

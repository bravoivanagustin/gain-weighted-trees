"""Tests and verdicts of H1.1, H1.2 and H3.1 (docs/project/04-design.md).

Reads one row per (unit, method, config) with the quantities of
``forest_decomposition.summarize`` and prints the configurations chosen on the
development units, the tests on the evaluation units and the verdict of each rule.

    uv run python analysis/compare_methods.py SUMMARY.csv [...]
    uv run python analysis/compare_methods.py --dev runs/E005/summary/*.csv   # development
    uv run python analysis/compare_methods.py --self-test   # dry run, synthetic units

SUMMARY.csv columns: unit, split (dev | eval), method (rf | extratrees | dietterich |
multinomial | family | local_maxima | top_p_control), config, V_M, rho, tree_brier, forest_acc. The
datasets of a group in MERGED form one unit whose value is the mean of theirs (03-data F06):
each dataset is analysed on its own (choices, fronts, Delta-rho) and the per-dataset values
are averaged, never the rows, whose configurations differ between datasets.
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
SYNTHETIC = ("twonorm", "threenorm", "ringnorm", "waveform")
NUMERIC = ("V_M", "rho", "tree_brier", "forest_acc", "val_acc")


# ------------------------------------------------------------------ helpers


def read_rows(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for key in NUMERIC:  # val_acc is missing before 0023 (E005-E008)
            r[key] = float(r.get(key) or "nan")
    return rows


def merge_values(values, merged=MERGED):
    """{dataset: value} -> {unit: value}. The datasets of a group in ``merged`` become one
    unit with the mean of their non-NaN values (NaN if all are NaN, e.g. no overlap in any).

    Values, not rows, are averaged: RF's ``mf`` labels depend on d, so a row-wise merge by
    label would mix configurations that exist in only one dataset (review 2026-12-14, #1)."""
    member = {u: name for name, units in merged.items() for u in units}
    groups = defaultdict(list)
    for name, v in values.items():
        groups[member.get(name, name)].append(v)
    return {
        u: float("nan") if np.all(np.isnan(vs)) else float(np.nanmean(vs))
        for u, vs in groups.items()
    }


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


def choose(unit, method):
    """The configuration of ``method`` with the best validation accuracy in this unit
    (mean over the K sets V_k; 0023). Ties keep the first in grid order. Refuses units
    without the method or without validation accuracies (runs before 0023)."""
    configs = [(c, row) for (m, c), row in unit.items() if m == method]
    if not configs or any(np.isnan(row["val_acc"]) for _, row in configs):
        raise ValueError(f"no validation accuracy for every {method} configuration")
    return max(configs, key=lambda cr: cr[1]["val_acc"])[0]


def test_h11(ev):
    """G* and R* chosen per unit on validation; r and a measured on test."""
    units = index(ev)
    chosen = {name: (choose(u, "family"), choose(u, "rf")) for name, u in units.items()}
    g = {n: units[n][("family", c[0])] for n, c in chosen.items()}
    r = {n: units[n][("rf", c[1])] for n, c in chosen.items()}
    ratio = np.array(list(merge_values({n: g[n]["V_M"] / r[n]["V_M"] - 1 for n in g}).values()))
    acc = np.array(
        list(merge_values({n: g[n]["forest_acc"] - r[n]["forest_acc"] for n in g}).values())
    )
    return {
        "n_units": len(ratio),
        "chosen": chosen,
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
            front.append((e, rho))
    return np.array(front)


def curve_at(front, e):
    """The front's rho at errors ``e``, linear between points; NaN outside its range."""
    out = np.interp(e, front[:, 0], front[:, 1])
    out[(e < front[0, 0]) | (e > front[-1, 0])] = np.nan
    return out


def delta_rho(family, competitors):
    """Mean rho difference (family - pointwise min of competitors) over the shared range,
    and the shared range as a fraction of the family's. NaN if there is none.

    The shared range is where the family's curve and at least one competitor's are both
    defined: a gap between competitors' fronts is not shared and is not bridged."""
    lo_c = min(f[0, 0] for f in competitors)
    hi_c = max(f[-1, 0] for f in competitors)
    lo, hi = max(family[0, 0], lo_c), min(family[-1, 0], hi_c)
    span = family[-1, 0] - family[0, 0]
    if hi <= lo or span <= 0:
        return float("nan"), 0.0
    e = np.linspace(lo, hi, GRID)
    comp = np.vstack([curve_at(f, e) for f in competitors])
    filled = np.where(np.isnan(comp), np.inf, comp).min(axis=0)
    comp = np.where(np.isinf(filled), np.nan, filled)  # NaN where no competitor is defined
    diff = curve_at(family, e) - comp
    both = ~np.isnan(diff[:-1]) & ~np.isnan(diff[1:])  # trapezoid intervals inside the range
    if not both.any():
        return float("nan"), 0.0
    widths = np.diff(e)[both]
    area = ((diff[:-1] + diff[1:]) / 2)[both] @ widths
    return float(area / widths.sum()), float(widths.sum() / span)


def unit_fronts(unit):
    by_method = defaultdict(list)
    for (method, _), row in unit.items():
        by_method[method].append((row["tree_brier"], row["rho"]))
    return {m: pareto_front(p) for m, p in by_method.items()}


def overlapping(d, frac):
    """Delta-rho if the shared range is at least MIN_OVERLAP_FRACTION, else NaN."""
    return d if frac >= MIN_OVERLAP_FRACTION else float("nan")


def split_overlap(values):
    """{unit: Delta-rho or NaN} -> (array of the units with overlap, names without)."""
    no_overlap = [u for u, v in values.items() if np.isnan(v)]
    return np.array([v for v in values.values() if not np.isnan(v)]), no_overlap


def test_h12(ev):
    total, per_comp = {}, defaultdict(dict)
    for name, unit in index(ev).items():
        fronts = unit_fronts(unit)
        total[name] = overlapping(*delta_rho(fronts["family"], [fronts[c] for c in COMPETITORS]))
        for c in COMPETITORS:
            per_comp[c][name] = overlapping(*delta_rho(fronts["family"], [fronts[c]]))
    deltas, no_overlap = split_overlap(merge_values(total))
    per_comp = {c: split_overlap(merge_values(v))[0] for c, v in per_comp.items()}
    return {
        "n_overlap": len(deltas),
        "no_overlap": no_overlap,
        "p": one_sided_wilcoxon(deltas) if len(deltas) else 1.0,
        "delta": hl_ci(deltas) if len(deltas) else (np.nan, np.nan, np.nan),
        "wins": int(np.sum(deltas < 0)),
        "per_competitor": {
            c: hodges_lehmann(v) if len(v) else float("nan") for c, v in per_comp.items()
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


# ------------------------------------------------------------------ H3.1


def test_h31(ev):
    """Local maxima front against the flat family's (test) and against the front of the
    top-p control, the flat draw truncated to as many candidates (competing explanation,
    0022), over the range they share."""
    total, control_d = {}, {}
    for name, unit in index(ev).items():
        fronts = unit_fronts(unit)
        missing = {"local_maxima", "family", "top_p_control"} - set(fronts)
        if missing:
            raise ValueError(f"{name}: H3.1 needs rows of {sorted(missing)}")
        lm, flat, control = fronts["local_maxima"], fronts["family"], fronts["top_p_control"]
        total[name] = overlapping(*delta_rho(lm, [flat]))
        control_d[name] = overlapping(*delta_rho(lm, [control]))
    deltas, no_overlap = split_overlap(merge_values(total))
    ctrl, _ = split_overlap(merge_values(control_d))
    return {
        "n_overlap": len(deltas),
        "no_overlap": no_overlap,
        "p": one_sided_wilcoxon(deltas) if len(deltas) else 1.0,
        "delta": hl_ci(deltas) if len(deltas) else (np.nan, np.nan, np.nan),
        "wins": int(np.sum(deltas < 0)),
        "control": hodges_lehmann(ctrl) if len(ctrl) else float("nan"),
        "n_control": len(ctrl),
    }


def verdict_h31(res, significant):
    """Same structure as H1.2: direction only; the control can refute (0022)."""
    _, lo, _ = res["delta"]
    if res["n_overlap"] and (lo > 0 or res["control"] >= 0):
        return "refuted"
    if res["n_overlap"] >= MIN_OVERLAP_UNITS and significant:
        return "supported"
    return "inconclusive"


# ------------------------------------------------------------------ report


def analyze(rows):
    ev = [r for r in rows if r["split"] == "eval"]
    h11, h12 = test_h11(ev), test_h12(ev)
    thresholds = holm({"H1.1": h11["p"], "H1.2": h12["p"]})
    out = {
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
    if any(r["method"] == "local_maxima" for r in ev):  # Q3: its own family, alpha alone
        h31 = test_h31(ev)
        significant = h31["p"] < ALPHA
        out["H3.1"] = {**h31, "verdict": verdict_h31(h31, significant)}
    return out


def report(out):
    h11, h12 = out["H1.1"], out["H1.2"]
    picks = defaultdict(int)
    for g, _ in h11["chosen"].values():  # per dataset
        picks[g] += 1
    print(f"family chosen on validation (configs: units): {dict(sorted(picks.items()))}")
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
    if "H3.1" in out:
        h = out["H3.1"]
        d = h["delta"]
        print(
            f"H3.1  units with overlap={h['n_overlap']} (without: {h['no_overlap']})  "
            f"p={h['p']:.4g} (alpha {ALPHA})  delta rho LM-flat HL={d[0]:+.4f} "
            f"[{d[1]:+.4f}, {d[2]:+.4f}]  wins={h['wins']}  vs top-p control "
            f"HL={h['control']:+.4f} ({h['n_control']} units)  -> {h['verdict'].upper()}"
        )


# ------------------------------------------------------------------ development


def dev_report(rows):
    """What the development run fixes and checks before freezing; descriptive, no test.

    Per unit: the configurations of H1.1 chosen on validation and their r and a (blank
    without validation accuracies), whether the family's rho range covers the
    competitors' (the grids must cover the curves) and H1.2's Delta-rho.
    """
    dev = [r for r in rows if r["split"] == "dev"]
    print(
        f"{'unit':<28} {'family*':<22} {'RF*':<6} {'r':>7} {'a pp':>6}  {'family rho':>15}  "
        f"{'others rho':>15}  {'delta rho':>9} {'overlap':>7}"
    )
    for name, unit in sorted(index(dev).items()):
        try:
            gc, rc = choose(unit, "family"), choose(unit, "rf")
            g, r = unit[("family", gc)], unit[("rf", rc)]
            ra = f"{g['V_M'] / r['V_M'] - 1:>+7.3f} {100 * (g['forest_acc'] - r['forest_acc']):>+6.2f}"
        except ValueError:  # no validation accuracies (runs before 0023) or partial unit
            gc, rc, ra = "-", "-", f"{'-':>7} {'-':>6}"
        rho = defaultdict(list)
        for (m, _), row in unit.items():
            if m in COMPETITORS + ("family",):
                rho["family" if m == "family" else "others"].append(row["rho"])
        if "family" not in rho:
            continue  # partial unit
        fronts = unit_fronts(unit)
        comps = [fronts[c] for c in COMPETITORS if c in fronts]
        d, frac = delta_rho(fronts["family"], comps) if comps else (float("nan"), 0.0)
        others = f"{min(rho['others']):>7.4f}-{max(rho['others']):<7.4f}" if rho["others"] else "-"
        tag = " (synthetic)" if name in SYNTHETIC else ""
        print(
            f"{name + tag:<28} {gc:<22} {rc:<6} {ra}  "
            f"{min(rho['family']):>7.4f}-{max(rho['family']):<7.4f}  "
            f"{others:>15}  {d:>+9.4f} {frac:>7.2f}"
        )


# ------------------------------------------------------------------ dry run


def fake_rows(rng, effect, acc_cost, unit_sd=0.0, n_dev=10, n_eval=23, q3=None):
    """Synthetic summaries. All methods trace the same curve: rho falls and the variance
    falls with it as the tree error grows, while accuracy only drops past the 9th config.
    The family's curve sits ``effect`` lower in rho and costs ``acc_cost`` of accuracy, with
    unit-to-unit spread ``unit_sd`` on both. ``q3 = (lm, control)`` adds the local maxima
    variant and the top-p control (3 configs), ``lm`` and ``control`` lower than the
    family's curve."""
    rows = []
    units = [(f"dev{i}", "dev") for i in range(n_dev)]
    units += [(f"eval{i}", "eval") for i in range(n_eval - 2)]
    units += [("mfeat-karhunen", "eval"), ("mfeat-morphological", "eval")]
    for unit, split in units:
        base_acc, base_var = rng.uniform(0.7, 0.95), rng.uniform(0.01, 0.05)
        fam_shift = effect + rng.normal(0, unit_sd)
        fam_cost = acc_cost + rng.normal(0, unit_sd / 4)
        shift = {"family": fam_shift}
        methods = COMPETITORS + ("family",)
        if q3 is not None:
            methods += ("local_maxima", "top_p_control")
            shift["local_maxima"] = fam_shift + q3[0] + rng.normal(0, unit_sd)
            shift["top_p_control"] = fam_shift + q3[1] + rng.normal(0, unit_sd)
        for method in methods:
            is_fam = method in ("family", "local_maxima", "top_p_control")
            labels = [f"c{j:02d}" for j in range(12 if method != "top_p_control" else 3)]
            for j, label in enumerate(labels):
                e = 0.15 + 0.02 * j + rng.normal(0, 0.002)
                if method == "top_p_control":
                    e = 0.25 + 0.04 * j + rng.normal(0, 0.002)
                rho = max(0.05, 0.7 - 1.5 * (e - 0.15) + shift.get(method, 0.0))
                acc = base_acc - 0.01 * max(0, j - 8) - (fam_cost if is_fam else 0.0)
                rows.append(
                    {
                        "unit": unit,
                        "split": split,
                        "method": method,
                        "config": label,
                        "V_M": base_var * rho / 0.5 * (1 + rng.normal(0, 0.01)),
                        "rho": rho + rng.normal(0, 0.002),
                        "tree_brier": e,
                        "forest_acc": acc + rng.normal(0, 0.001),
                        "val_acc": acc + rng.normal(0, 0.003),  # choices are noisy too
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
    # H3.1: (lm, control) shifts in rho relative to the flat family, and acceptable verdicts.
    q3 = {
        "local maxima lower, control as flat": ((-0.05, 0.0), {"supported"}),
        "local maxima higher": ((0.05, 0.0), {"refuted"}),
        "local maxima lower, control lower still (truncation)": ((-0.05, -0.07), {"refuted"}),
        "no difference": ((0.0, 0.0), {"refuted", "inconclusive"}),
    }
    for label, (shifts, want) in q3.items():
        out = analyze(fake_rows(rng, 0.0, 0.0, q3=shifts))
        got = out["H3.1"]["verdict"]
        status = "ok" if got in want else "UNEXPECTED"
        ok &= status == "ok"
        print(f"--- H3.1 {label}: expected {'|'.join(sorted(want))}, got {got} [{status}]")
        report(out)
    return 0 if ok else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("summary", nargs="*", help="CSVs of per-configuration summaries")
    parser.add_argument("--self-test", action="store_true", help="dry run on synthetic units")
    parser.add_argument("--dev", action="store_true", help="development report only")
    args = parser.parse_args(argv)
    if args.self_test:
        return self_test()
    if not args.summary:
        parser.error("give SUMMARY.csv or --self-test")
    rows = []
    for path in args.summary:
        rows.extend(read_rows(path))
    if args.dev:
        dev_report(rows)
    else:
        report(analyze(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())

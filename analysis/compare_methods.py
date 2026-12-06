"""Tests and verdicts of H1.1, H1.2 and H3.1 (docs/project/04-design.md).

Reads one row per (unit, method, config) with the quantities of
``forest_decomposition.summarize`` and prints the configurations chosen on the
development units, the tests on the evaluation units and the verdict of each rule.

    uv run python analysis/compare_methods.py SUMMARY.csv [...]
    uv run python analysis/compare_methods.py --dev runs/E005/summary/*.csv   # development
    uv run python analysis/compare_methods.py --self-test   # dry run, synthetic units

SUMMARY.csv columns: unit, split (dev | eval), method (rf | extratrees | dietterich |
multinomial | family | local_maxima | top_p_control), config, V_M, rho, tree_brier, forest_acc. Units listed in
MERGED are averaged into one before testing (03-data F06).
"""

import argparse
import csv
import math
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
# The rules of m(d) (Shared setup). An RF config is one rule, the same in every dataset:
# "mf=3" means sqrt(d) with d = 8 but 2*sqrt(d) with d = 2, so H1.1 chooses among rules.
MF_RULES = {
    "1": lambda d: 1,
    "sqrt/4": lambda d: math.sqrt(d) / 4,
    "sqrt/2": lambda d: math.sqrt(d) / 2,
    "sqrt": lambda d: math.sqrt(d),
    "2sqrt": lambda d: 2 * math.sqrt(d),
    "d/8": lambda d: d / 8,
    "d/4": lambda d: d / 4,
    "3d/8": lambda d: 3 * d / 8,
    "d/2": lambda d: d / 2,
    "5d/8": lambda d: 5 * d / 8,
    "3d/4": lambda d: 3 * d / 4,
    "d": lambda d: d,
}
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


def rule_value(rule, d):
    return min(max(1, math.ceil(MF_RULES[rule](d))), d)


def rf_by_rule(rows):
    """RF rows relabeled by their m(d) rule; an ``mf=N`` row serves every rule giving N.

    d is the largest ``max_features`` of the unit's RF rows (m(d) always contains d).
    Other methods' rows pass unchanged: their configs mean the same in every dataset.
    """
    d_of = defaultdict(int)
    for r in rows:
        if r["method"] == "rf":
            d_of[r["unit"]] = max(d_of[r["unit"]], int(r["config"].removeprefix("mf=")))
    out = []
    for r in rows:
        if r["method"] != "rf":
            out.append(r)
            continue
        mf, d = int(r["config"].removeprefix("mf=")), d_of[r["unit"]]
        out.extend({**r, "config": rule} for rule in MF_RULES if rule_value(rule, d) == mf)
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
    """The same rule for RF and the family, on the 10 development datasets.

    ``dev`` must have RF rows labeled by rule (``rf_by_rule``); synthetic units are left
    out, as the design says ("en los 10 datasets dev").

    R_acc is the RF config with the best mean accuracy. For each method, the chosen config
    is the one that keeps accuracy within DELTA_ACC of R_acc in the most units, and among
    those, has the lowest median V_M / V_M(R_acc). Returns (R_acc, R*, G*).
    """
    units = [u for name, u in index(dev).items() if name not in SYNTHETIC]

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


# ------------------------------------------------------------------ H3.1


def test_h31(ev):
    """Local maxima front against the flat family's (test) and against the front of the
    top-p control, the flat draw truncated to as many candidates (competing explanation,
    0022), over the range they share."""
    deltas, ctrl, no_overlap = [], [], []
    for name, unit in index(ev).items():
        by_method = defaultdict(list)
        for (method, _), row in unit.items():
            by_method[method].append((row["tree_brier"], row["rho"]))
        lm = pareto_front(by_method["local_maxima"])
        flat = pareto_front(by_method["family"])
        control = pareto_front(by_method["top_p_control"])
        d, frac = delta_rho(lm, [flat])
        if np.isnan(d) or frac < MIN_OVERLAP_FRACTION:
            no_overlap.append(name)
        else:
            deltas.append(d)
        dc, fc = delta_rho(lm, [control])
        if not np.isnan(dc) and fc >= MIN_OVERLAP_FRACTION:
            ctrl.append(dc)
    deltas = np.array(deltas)
    return {
        "n_overlap": len(deltas),
        "no_overlap": no_overlap,
        "p": one_sided_wilcoxon(deltas) if len(deltas) else 1.0,
        "delta": hl_ci(deltas) if len(deltas) else (np.nan, np.nan, np.nan),
        "wins": int(np.sum(deltas < 0)),
        "control": hodges_lehmann(ctrl) if ctrl else float("nan"),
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
    rows = merge_units(rows)
    dev = [r for r in rows if r["split"] == "dev"]
    ev = [r for r in rows if r["split"] == "eval"]
    r_acc, rf_star, fam_star = select_configs(rf_by_rule(dev))
    h11, h12 = test_h11(rf_by_rule(ev), rf_star, fam_star), test_h12(ev)
    thresholds = holm({"H1.1": h11["p"], "H1.2": h12["p"]})
    out = {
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
    if any(r["method"] == "local_maxima" for r in ev):  # Q3: its own family, alpha alone
        h31 = test_h31(ev)
        significant = h31["p"] < ALPHA
        out["H3.1"] = {**h31, "verdict": verdict_h31(h31, significant)}
    return out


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

    The configurations of H1.1 chosen on the 10 dev datasets, their r and a on each dev
    unit, and per unit whether the family's rho range covers the competitors' (the grids
    must cover the curves) and H1.2's Delta-rho.
    """
    dev = [r for r in merge_units(rows) if r["split"] == "dev"]
    r_acc, rf_star, fam_star = select_configs(rf_by_rule(dev))
    print(f"chosen on dev: most accurate RF {r_acc}; RF* {rf_star}; family* {fam_star}")
    by_rule = index(rf_by_rule(dev))
    print(
        f"{'unit':<28} {'r':>7} {'a pp':>6}  {'family rho':>15}  {'others rho':>15}  "
        f"{'delta rho':>9} {'overlap':>7}"
    )
    for name, unit in sorted(index(dev).items()):
        g, r = by_rule[name][("family", fam_star)], by_rule[name][("rf", rf_star)]
        rho = defaultdict(list)
        for (m, _), row in unit.items():
            if m in COMPETITORS + ("family",):
                rho["family" if m == "family" else "others"].append(row["rho"])
        fronts = unit_fronts(unit)
        d, frac = delta_rho(fronts["family"], [fronts[c] for c in COMPETITORS])
        tag = " (synthetic)" if name in SYNTHETIC else ""
        print(
            f"{name + tag:<28} {g['V_M'] / r['V_M'] - 1:>+7.3f} "
            f"{100 * (g['forest_acc'] - r['forest_acc']):>+6.2f}  "
            f"{min(rho['family']):>7.4f}-{max(rho['family']):<7.4f}  "
            f"{min(rho['others']):>7.4f}-{max(rho['others']):<7.4f}  {d:>+9.4f} {frac:>7.2f}"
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
            if method == "rf":  # max_features with d = 64: ten distinct values
                labels = [f"mf={v}" for v in sorted({rule_value(r, 64) for r in MF_RULES})]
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

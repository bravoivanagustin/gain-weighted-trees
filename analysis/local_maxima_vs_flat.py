"""Local maxima variant against the flat family on development units (Q3, exploratory).

Per unit, the same Delta-rho of H1.2 (mean rho difference at equal tree error over
the shared range of the Pareto fronts) for local maxima against the flat family and
against the competitors, plus the paired change of accuracy and V_M config by config.

    uv run python analysis/local_maxima_vs_flat.py runs/E005/summary/*.csv runs/E006/summary/*.csv
"""

import sys
from collections import defaultdict

import numpy as np
from compare_methods import (
    COMPETITORS,
    SYNTHETIC,
    delta_rho,
    hodges_lehmann,
    index,
    merge_units,
    read_rows,
    unit_fronts,
)


def main(paths):
    rows = merge_units([r for p in paths for r in read_rows(p)])
    by_unit = index(rows)
    print(
        f"{'unit':<28} {'dRho LM-flat':>12} {'ovl':>5} {'rel':>6}  {'dRho LM-comp':>12} "
        f"{'dRho flat-comp':>14}  {'acc pp':>6} {'V_M %':>6}  {'best acc LM/flat':>16}"
    )
    agg = defaultdict(list)
    for name, unit in sorted(by_unit.items()):
        if not any(m == "local_maxima" for m, _ in unit):
            continue
        fronts = unit_fronts(unit)
        lm, flat = fronts["local_maxima"], fronts["family"]
        comps = [fronts[c] for c in COMPETITORS]
        d, frac = delta_rho(lm, [flat])
        mean_rho = np.mean([r for _, r in flat])
        dc, _ = delta_rho(lm, comps)
        df, _ = delta_rho(flat, comps)
        pairs = [(unit[("local_maxima", c)], unit[("family", c)]) for m, c in unit if m == "family"]
        acc = np.array([a["forest_acc"] - b["forest_acc"] for a, b in pairs])
        vm = np.array([a["V_M"] / b["V_M"] - 1 for a, b in pairs])
        best = (
            max(a["forest_acc"] for a, _ in pairs),
            max(b["forest_acc"] for _, b in pairs),
        )
        tag = " (synthetic)" if name in SYNTHETIC else ""
        print(
            f"{name + tag:<28} {d:>+12.5f} {frac:>5.2f} {d / mean_rho:>+6.1%}  {dc:>+12.5f} "
            f"{df:>+14.5f}  {100 * np.median(acc):>+6.2f} {100 * np.median(vm):>+6.1f}  "
            f"{best[0]:>7.4f}/{best[1]:<7.4f}"
        )
        agg["d"].append(d)
        agg["rel"].append(d / mean_rho)
        agg["acc"].append(np.median(acc))
        agg["vm"].append(np.median(vm))
        agg["best"].append(best[0] - best[1])
    d = np.array(agg["d"])
    print(
        f"\nunits {len(d)}; LM front below flat (dRho<0) in {int(np.sum(d < 0))}; "
        f"HL dRho {hodges_lehmann(d):+.5f}, relative {hodges_lehmann(agg['rel']):+.1%}; "
        f"median paired acc {100 * np.median(agg['acc']):+.2f} pp, V_M "
        f"{100 * np.median(agg['vm']):+.1f} %; best acc LM-flat median "
        f"{100 * np.median(agg['best']):+.2f} pp"
    )


if __name__ == "__main__":
    main(sys.argv[1:])

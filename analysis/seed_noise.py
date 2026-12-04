"""Seed noise of the mechanism quantities: one run against its replicate on other L_k.

Both runs have the same units, configurations, test sets and M; they differ only in the
training sets (L_0 … L_19 against L_20 … L_39) and the forest seeds. For each
configuration the difference between the two estimates gives the noise of one run;
for each unit, H1.2's Delta-rho (family front minus the competitors' frontier,
``compare_methods.delta_rho``) is computed in both, to see whether its sign survives.
Descriptive, on development units only: no test, no selection.

    uv run python analysis/seed_noise.py --a runs/E002 runs/E003 --b runs/E004
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_methods import (  # noqa: E402
    COMPETITORS,
    MIN_OVERLAP_FRACTION,
    delta_rho,
    index,
    read_rows,
    unit_fronts,
)


def load(run_dirs):
    rows = []
    for d in run_dirs:
        for path in sorted((d / "summary").glob("*.csv")):
            rows.extend(read_rows(path))
    return index(rows)


def paired(a, b):
    """{unit: [(key, row_a, row_b)]} for the configurations present in both runs."""
    return {u: [(k, a[u][k], b[u][k]) for k in a[u] if k in b.get(u, {})] for u in a}


def front_deltas(unit):
    fronts = unit_fronts(unit)
    out = {}
    d, frac = delta_rho(fronts["family"], [fronts[c] for c in COMPETITORS])
    out["all"] = d if frac >= MIN_OVERLAP_FRACTION else float("nan")
    for c in COMPETITORS:
        d, frac = delta_rho(fronts["family"], [fronts[c]])
        out[c] = d if frac >= MIN_OVERLAP_FRACTION else float("nan")
    return out


def report(a, b):
    pairs = paired(a, b)
    print("Ruido de una corrida por configuración: desvío = |A - B| mediano / sqrt(2) x 1.48")
    print(
        f"{'unidad':<10} {'n':>3} {'rho rel %':>10} {'rho abs':>9} {'Brier árbol':>12} "
        f"{'acc pp':>7} {'V_M rel %':>10}"
    )
    for unit, ps in sorted(pairs.items()):
        if not ps:
            continue

        def sd(f, ps=ps):
            # Robust per-run SD from paired differences: MAD of A-B is ~0.674*sqrt(2)*sd.
            diffs = np.array([f(ra, rb) for _, ra, rb in ps])
            return float(np.median(np.abs(diffs)) / 0.6745 / np.sqrt(2))

        print(
            f"{unit:<10} {len(ps):>3} "
            f"{100 * sd(lambda x, y: 2 * (x['rho'] - y['rho']) / (x['rho'] + y['rho'])):>10.1f} "
            f"{sd(lambda x, y: x['rho'] - y['rho']):>9.4f} "
            f"{sd(lambda x, y: x['tree_brier'] - y['tree_brier']):>12.4f} "
            f"{100 * sd(lambda x, y: x['forest_acc'] - y['forest_acc']):>7.2f} "
            f"{100 * sd(lambda x, y: 2 * (x['V_M'] - y['V_M']) / (x['V_M'] + y['V_M'])):>10.1f}"
        )

    print("\nDelta-rho de H1.2 (familia - frontera; negativo = la familia queda abajo)")
    keys = ["all", *COMPETITORS]
    print(f"{'unidad':<10} {'run':<4} " + " ".join(f"{k:>12}" for k in keys))
    for unit in sorted(pairs):
        methods = {m for m, _ in b.get(unit, {})}
        if not {"family", *COMPETITORS} <= methods:
            continue
        for tag, run in (("A", a), ("B", b)):
            d = front_deltas(run[unit])
            print(f"{unit:<10} {tag:<4} " + " ".join(f"{d[k]:>12.4f}" for k in keys))
        # rho level of the family's front, to read Delta-rho on a relative scale
        fam = unit_fronts(a[unit])["family"]
        print(
            f"{'':<10} {'':<4} (rho del frente de la familia: {fam[:, 1].min():.4f} a "
            f"{fam[:, 1].max():.4f})"
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--a", type=Path, nargs="+", required=True)
    parser.add_argument("--b", type=Path, nargs="+", required=True)
    args = parser.parse_args(argv)
    report(load(args.a), load(args.b))
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Figures of mechanism runs: one per unit, from RUN_DIR/summary/<unit>.csv.

With several run directories, the rows of each unit are pooled (for example, a run with
a wider family grid next to the pilot) and the figures go to the first directory.

Left: the plane of H1.2, error of each tree (Brier) against rho, every configuration as
a point and each method's Pareto front as a line. Right: forest accuracy against the
forest's variance V_M, the plane of H1.1. Descriptive only: no test, no selection.

    uv run python analysis/plot_mechanism.py runs/E002 [runs/E003 ...]
"""

import argparse
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_methods import pareto_front  # noqa: E402

# Categorical slots of the reference palette (dataviz skill), in fixed order, plus a
# marker per method so identity never rests on color alone.
STYLE = {
    "family": ("#2a78d6", "o", "familia (nuestra)"),
    "rf": ("#eb6834", "s", "RF (max_features)"),
    "extratrees": ("#1baf7a", "^", "ExtraTrees"),
    "dietterich": ("#eda100", "D", "Dietterich top-k"),
    "multinomial": ("#6250d6", "v", "Multinomial RF"),
    "local_maxima": ("#e87ba4", "P", "familia, máximos locales (Q3)"),
}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def read(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ("rho", "tree_brier", "V_M", "forest_acc"):
            r[k] = float(r[k])
    return rows


def _axes(ax, xlabel, ylabel):
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.grid(color=GRID, linewidth=0.8)
    ax.tick_params(colors=MUTED)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)


def temperature_tag(config):
    """Short label of a family config ("0.2" for scale=max, "w0.01" for scale=weight).

    Configs with top_p are left unlabeled, so the labels do not pile up.
    """
    scale, t, top_p = config.split(":")
    if top_p != "top_p=None":
        return ""
    t = t.removeprefix("T=")
    return t if scale == "max" else f"w{t}"


def plot_unit(rows, out):
    unit = rows[0]["unit"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.6), constrained_layout=True)
    for method, (color, marker, label) in STYLE.items():
        pts = [r for r in rows if r["method"] == method]
        if not pts:
            continue
        x = [r["tree_brier"] for r in pts]
        y = [r["rho"] for r in pts]
        left.scatter(x, y, s=22, color=color, marker=marker, alpha=0.45, linewidths=0)
        front = pareto_front(list(zip(x, y, strict=True)))
        left.plot(
            front[:, 0],
            front[:, 1],
            color=color,
            marker=marker,
            markersize=6,
            linewidth=2,
            label=label,
        )
        if method in ("family", "local_maxima"):
            for r in pts:
                tag = temperature_tag(r["config"])
                if tag:
                    left.annotate(
                        tag,
                        (r["tree_brier"], r["rho"]),
                        xytext=(4, 3),
                        textcoords="offset points",
                        fontsize=7,
                        color=MUTED,
                    )
        right.scatter(
            [r["V_M"] for r in pts],
            [100 * r["forest_acc"] for r in pts],
            s=36,
            color=color,
            marker=marker,
            label=label,
            edgecolors="white",
            linewidths=0.8,
        )
    _axes(left, "error de cada árbol (Brier medio)", "ρ̄ (fracción de varianza debida a L)")
    left.set_title(
        "Mecanismo: ρ̄ contra error de cada árbol\n(abajo y a la izquierda es mejor)",
        color=INK,
        fontsize=11,
        loc="left",
    )
    _axes(right, "varianza del bosque V_M", "accuracy del bosque (%)")
    right.set_title(
        "Resultado: accuracy contra varianza del bosque\n(arriba y a la izquierda es mejor)",
        color=INK,
        fontsize=11,
        loc="left",
    )
    left.legend(frameon=False, fontsize=9, labelcolor=INK)
    fig.suptitle(
        f"{unit} — K = {rows[0]['n_forests']} bosques × M = {rows[0]['n_trees']} "
        "árboles por configuración",
        color=INK,
        fontsize=12,
        x=0.01,
        ha="left",
    )
    fig.savefig(out, dpi=130, facecolor="white")
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("run_dirs", type=Path, nargs="+")
    args = parser.parse_args(argv)
    out_dir = args.run_dirs[0] / "figures"
    out_dir.mkdir(exist_ok=True)
    units = {}
    for run_dir in args.run_dirs:
        for path in sorted((run_dir / "summary").glob("*.csv")):
            units.setdefault(path.stem, []).extend(read(path))
    for unit, rows in sorted(units.items()):
        if rows:
            plot_unit(rows, out_dir / f"{unit}.png")
            print(out_dir / f"{unit}.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())

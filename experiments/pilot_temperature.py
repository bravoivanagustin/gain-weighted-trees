"""Pilot E001: how many splits does GainWeightedSelector really sample from, per T?

Spec 02, §8. Single trees on synthetic data, fit on all rows. It records, for every
internal node: depth, node weight fraction, number of candidates, the largest gain and the
effective number of candidates ``1 / sum(p**2)``; for every tree: depth and leaves. It never
predicts, so it measures neither error nor rho.

Usage: uv run python experiments/pilot_temperature.py CONFIG OUT_DIR
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification

from gwtree import DecisionTreeClassifier, GainWeightedSelector
from gwtree._tree import TREE_LEAF


class Recorder:
    """Delegates to a GainWeightedSelector and records the distribution at each node."""

    def __init__(self, selector):
        self.selector = selector
        self.rows = []

    def validate(self):
        self.selector.validate()

    def select(self, candidates, rng):
        k = self.selector.select(candidates, rng)
        if len(candidates):
            p = self.selector.probabilities(candidates)
            self.rows.append(
                {
                    "weight_fraction": candidates.weight_fraction,
                    "n_candidates": len(candidates),
                    "g_max": float(candidates.gain.max()),
                    "n_eff": float(1.0 / np.sum(p**2)),
                }
            )
        return k


def node_depths(tree):
    depth = np.zeros(tree.node_count, dtype=int)
    for node in range(tree.node_count):  # preorder: parents come first
        for child in (tree.children_left[node], tree.children_right[node]):
            if child != TREE_LEAF:
                depth[child] = depth[node] + 1
    return depth


def main(argv=None):
    parser = argparse.ArgumentParser(description="Pilot E001: calibrate T (spec 02, section 8).")
    parser.add_argument("config", type=Path)
    parser.add_argument("out_dir", type=Path)
    args = parser.parse_args(argv)
    cfg = json.loads(args.config.read_text())
    args.out_dir.mkdir(parents=True, exist_ok=True)

    node_rows, tree_rows = [], []
    for ds in cfg["datasets"]:
        params = {k: v for k, v in ds.items() if k != "name"}
        X, y = make_classification(random_state=0, **params)
        for scale, temps in cfg["temperatures"].items():
            for t in temps:
                for seed in cfg["seeds"]:
                    rec = Recorder(GainWeightedSelector(temperature=t, scale=scale))
                    clf = DecisionTreeClassifier(
                        selector=rec, max_features=cfg["max_features"], random_state=seed
                    )
                    tree = clf.fit(X, y).tree_
                    internal = np.flatnonzero(tree.children_left != TREE_LEAF)
                    # Select is called in node-id order; with min_impurity_decrease = 0 every
                    # node with candidates is split, so calls map one to one onto internal nodes.
                    if len(internal) != len(rec.rows):
                        sys.exit(f"{len(internal)} internal nodes but {len(rec.rows)} calls")
                    depth = node_depths(tree)
                    key = {"dataset": ds["name"], "scale": scale, "temperature": t, "seed": seed}
                    for node, row in zip(internal, rec.rows, strict=True):
                        node_rows.append({**key, "depth": int(depth[node]), **row})
                    tree_rows.append(
                        {
                            **key,
                            "depth": tree.max_depth,
                            "leaves": int(np.sum(tree.children_left == TREE_LEAF)),
                        }
                    )

    for name, rows in (("nodes.csv", node_rows), ("trees.csv", tree_rows)):
        with open(args.out_dir / name, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    summary = summarize(pd.DataFrame(node_rows), pd.DataFrame(tree_rows))
    (args.out_dir / "summary.txt").write_text(summary)
    print(summary)
    print(f"{len(tree_rows)} trees, {len(node_rows)} internal nodes -> {args.out_dir}")
    return 0


DEPTH_BINS = [-1, 0, 2, 5, 9, np.inf]
DEPTH_LABELS = ["0", "1-2", "3-5", "6-9", "10+"]


def summarize(nodes, trees):
    nodes = nodes.assign(depth_bin=pd.cut(nodes["depth"], DEPTH_BINS, labels=DEPTH_LABELS))
    keys = ["dataset", "scale", "temperature"]
    out = []
    pd.set_option("display.width", 200)

    out.append("== Median effective candidates (1/sum p^2) by depth ==")
    out.append(
        nodes.pivot_table(
            index=keys, columns="depth_bin", values="n_eff", aggfunc="median", observed=False
        )
        .round(1)
        .to_string()
    )
    out.append("\n== Median candidates per node by depth (sampling space) ==")
    out.append(
        nodes[nodes["temperature"] == 0]
        .pivot_table(
            index="dataset",
            columns="depth_bin",
            values="n_candidates",
            aggfunc="median",
            observed=False,
        )
        .to_string()
    )
    out.append("\n== Median g_max and weight_fraction by depth (T = 0 trees) ==")
    greedy = nodes[nodes["temperature"] == 0]
    for col in ("g_max", "weight_fraction"):
        out.append(f"-- {col}")
        out.append(
            greedy.pivot_table(
                index="dataset", columns="depth_bin", values=col, aggfunc="median", observed=False
            )
            .map(lambda v: f"{v:.2e}")
            .to_string()
        )
    out.append("\n== Tree size (mean over seeds) ==")
    out.append(trees.groupby(keys)[["depth", "leaves"]].mean().round(1).to_string())
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    sys.exit(main())

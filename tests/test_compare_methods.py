"""Pieces of the analysis of H1.1, H1.2 and H3.1 (analysis/compare_methods.py)."""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import compare_methods  # noqa: E402


def row(unit, method, config, val_acc, V_M=1.0, forest_acc=0.9):
    return {
        "unit": unit,
        "split": "eval",
        "method": method,
        "config": config,
        "val_acc": val_acc,
        "V_M": V_M,
        "forest_acc": forest_acc,
        "rho": 0.1,
        "tree_brier": 0.2,
    }


def test_choice_is_the_best_validation_accuracy_with_ties_in_grid_order():
    unit = compare_methods.index(
        [row("u", "rf", "mf=1", 0.80), row("u", "rf", "mf=2", 0.85), row("u", "rf", "mf=3", 0.85)]
    )["u"]
    assert compare_methods.choose(unit, "rf") == "mf=2"


def test_h11_chooses_per_unit_on_validation_and_measures_on_test():
    rows = []
    for i in range(6):
        u = f"u{i}"
        # validation prefers a different config in each unit; test accuracy would not
        best = "T=1" if i % 2 else "T=0.1"
        for c in ("T=0.1", "T=1"):
            rows.append(row(u, "family", c, 0.9 if c == best else 0.8, V_M=0.5, forest_acc=0.7))
        rows.append(row(u, "rf", "mf=1", 0.9, V_M=1.0, forest_acc=0.95))
    res = compare_methods.test_h11(rows)
    assert res["chosen"]["u0"] == ("T=0.1", "mf=1") and res["chosen"]["u1"] == ("T=1", "mf=1")
    np.testing.assert_allclose(res["r"][0], -0.5)
    np.testing.assert_allclose(res["a"][0], -0.25)


def test_rows_without_validation_accuracy_read_as_nan(tmp_path):
    path = tmp_path / "s.csv"
    path.write_text(
        "unit,split,method,config,V_M,rho,tree_brier,forest_acc\nu,dev,rf,mf=1,1,0.1,0.2,0.9\n"
    )
    (r,) = compare_methods.read_rows(path)
    assert np.isnan(r["val_acc"])

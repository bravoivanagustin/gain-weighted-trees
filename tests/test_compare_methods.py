"""Pieces of the analysis of H1.1, H1.2 and H3.1 (analysis/compare_methods.py)."""

import sys
from pathlib import Path

import numpy as np
import pytest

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


def test_choice_refuses_missing_validation_accuracy():
    unit = compare_methods.index(
        [row("u", "rf", "mf=1", float("nan")), row("u", "rf", "mf=2", 0.9)]
    )["u"]
    with pytest.raises(ValueError, match="validation"):
        compare_methods.choose(unit, "rf")


def test_a_gap_between_competitor_fronts_is_not_shared_range():
    family = np.array([[0.10, 0.5], [0.35, 0.1]])
    a = np.array([[0.10, 0.6], [0.15, 0.5]])
    b = np.array([[0.30, 0.3], [0.35, 0.2]])
    d, frac = compare_methods.delta_rho(family, [a, b])
    assert abs(frac - 0.4) < 0.02  # only [0.10, 0.15] and [0.30, 0.35] are compared
    # family - competitor over those two stretches only, nothing interpolated in between
    e1 = np.linspace(0.10, 0.15, 50)
    e2 = np.linspace(0.30, 0.35, 50)
    fam = lambda e: np.interp(e, family[:, 0], family[:, 1])  # noqa: E731
    want = np.mean(
        np.r_[fam(e1) - np.interp(e1, a[:, 0], a[:, 1]), fam(e2) - np.interp(e2, b[:, 0], b[:, 1])]
    )
    assert abs(d - want) < 0.01


def test_merged_pair_averages_per_dataset_values_not_rows():
    # RF's mf labels depend on d: mf=8 exists only in karhunen and is its best on
    # validation. The merged unit must be the mean of each dataset's own r and a.
    rows = [
        row("mfeat-karhunen", "family", "T=1", 0.95, V_M=0.9, forest_acc=0.95),
        row("mfeat-karhunen", "rf", "mf=1", 0.90, V_M=1.0, forest_acc=0.90),
        row("mfeat-karhunen", "rf", "mf=8", 0.96, V_M=1.0, forest_acc=0.96),
        row("mfeat-morphological", "family", "T=1", 0.70, V_M=0.8, forest_acc=0.70),
        row("mfeat-morphological", "rf", "mf=1", 0.70, V_M=1.0, forest_acc=0.70),
    ]
    rows += [row("other", m, "c", 0.9) for m in ("family", "rf")]
    res = compare_methods.test_h11(rows)
    assert res["n_units"] == 2
    assert res["chosen"]["mfeat-karhunen"] == ("T=1", "mf=8")
    # karhunen r = -0.1, a = -0.01; morphological r = -0.2, a = 0; other r = a = 0
    assert sorted(
        compare_methods.merge_values(
            {"mfeat-karhunen": -0.1, "mfeat-morphological": -0.2, "x": 0.0}
        ).items()
    ) == [
        ("mfeat", pytest.approx(-0.15)),
        ("x", 0.0),
    ]
    assert res["r"][0] == pytest.approx((-0.15 + 0.0) / 2)


def test_merged_pair_without_overlap_in_one_dataset_keeps_the_other():
    values = {"mfeat-karhunen": float("nan"), "mfeat-morphological": 0.002, "x": float("nan")}
    merged = compare_methods.merge_values(values)
    assert merged["mfeat"] == pytest.approx(0.002)
    assert np.isnan(merged["x"])

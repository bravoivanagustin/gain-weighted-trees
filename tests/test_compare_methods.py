"""Pieces of the analysis of H1.1 and H1.2 (analysis/compare_methods.py)."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "experiments"))
import compare_methods  # noqa: E402
import mechanism  # noqa: E402


def test_rules_give_the_runner_grid():
    for d in range(1, 120):
        values = {compare_methods.rule_value(r, d) for r in compare_methods.MF_RULES}
        assert sorted(values) == mechanism.max_features_grid(d)


def test_rf_rows_are_relabeled_by_rule():
    rows = [
        {"unit": "u", "method": "rf", "config": f"mf={v}"} for v in mechanism.max_features_grid(8)
    ] + [{"unit": "u", "method": "family", "config": "max:T=1.0:top_p=None"}]
    out = compare_methods.rf_by_rule(rows)
    by_rule = {r["config"]: r for r in out if r["method"] == "rf"}
    assert set(by_rule) == set(compare_methods.MF_RULES)
    # with d = 8, sqrt(d) and 3d/8 both round up to 3
    assert by_rule["sqrt"] is not by_rule["3d/8"]
    assert by_rule["sqrt"] == {**rows[2], "config": "sqrt"}
    assert by_rule["3d/8"]["config"] == "3d/8" and rows[2]["config"] == "mf=3"
    assert [r for r in out if r["method"] == "family"] == rows[-1:]

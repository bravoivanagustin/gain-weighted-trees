"""The runner of the measurement protocol (experiments/mechanism.py)."""

import csv
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import mechanism  # noqa: E402


@pytest.mark.parametrize(
    "d, expected",
    [
        (1, [1]),
        (4, [1, 2, 3, 4]),
        (8, [1, 2, 3, 4, 5, 6, 8]),
        (21, [1, 2, 3, 5, 6, 8, 10, 11, 14, 16, 21]),
    ],
)
def test_max_features_grid(d, expected):
    assert mechanism.max_features_grid(d) == expected


@pytest.mark.parametrize("method", mechanism.METHODS)
def test_at_most_twelve_configurations(method):
    for d in (4, 21, 64):
        configs = mechanism.configurations(method, d)
        assert 1 <= len(configs) <= 12
        assert len({label for label, _ in configs}) == len(configs)


def test_held_out_datasets_are_refused_in_development():
    with pytest.raises(ValueError, match="heldout dataset"):
        mechanism.Unit("vehicle", "dev", K=2)


def fake_load(n):
    """Stands in for ``datasets.load`` (data/ is not in git): column 0 is the row id."""

    def load(_did):
        X = np.column_stack([np.arange(n), np.zeros(n)]).astype(np.float32)
        y = (np.arange(n) % 3 == 0).astype(np.intp)
        return X, y

    return load


def test_training_sets_are_fixed_by_k_and_disjoint_from_test(monkeypatch):
    monkeypatch.setattr(mechanism.datasets, "load", fake_load(522))  # kc2 has 522 rows
    unit = mechanism.Unit("kc2", "dev", K=2)
    X0, _ = unit.training_set(0)
    np.testing.assert_array_equal(X0, unit.training_set(0)[0])
    assert not np.array_equal(X0, unit.training_set(1)[0])
    assert len(X0) == len(unit.y_pool) // 2
    assert len(unit.y_pool) + len(unit.y_test) == 522
    assert len(unit.y_test) == round(522 / 3)
    rows = set(X0[:, 0])
    assert len(rows) == len(X0)  # without replacement
    assert rows.isdisjoint(unit.X_test[:, 0])  # the test set never trains


def test_large_datasets_are_truncated_to_5000_rows(monkeypatch):
    monkeypatch.setattr(mechanism.datasets, "load", fake_load(10_992))  # pendigits
    unit = mechanism.Unit("pendigits", "dev", K=2)
    assert len(unit.y_pool) + len(unit.y_test) == mechanism.N_MAX


def test_validation_set_is_the_rest_of_the_pool(monkeypatch):
    monkeypatch.setattr(mechanism.datasets, "load", fake_load(522))
    unit = mechanism.Unit("kc2", "dev", K=2)
    X0, _ = unit.training_set(0)
    V0, yv = unit.validation_set(0)
    assert len(V0) + len(X0) == len(unit.y_pool) and len(yv) == len(V0)
    assert set(V0[:, 0]).isdisjoint(X0[:, 0])
    assert set(V0[:, 0]).isdisjoint(unit.X_test[:, 0])
    assert set(V0[:, 0]) | set(X0[:, 0]) == set(unit.X_pool[:, 0])


def test_synthetic_validation_sets_are_fresh_points():
    unit = mechanism.Unit("twonorm", "dev", K=2)
    V0, _ = unit.validation_set(0)
    assert len(V0) == unit.m
    for other in (unit.training_set(0)[0], unit.validation_set(1)[0], unit.X_test[: unit.m]):
        assert not np.array_equal(V0, other)
    ev = mechanism.Unit("twonorm", "heldout", K=2)
    assert not np.array_equal(V0, ev.validation_set(0)[0])


def test_synthetic_development_and_evaluation_seeds_differ():
    dev = mechanism.Unit("twonorm", "dev", K=2)
    ev = mechanism.Unit("twonorm", "heldout", K=2)
    assert not np.array_equal(dev.X_test, ev.X_test)
    assert not np.array_equal(dev.training_set(0)[0], ev.training_set(0)[0])
    assert len(dev.y_test) == mechanism.SYNTHETIC_TEST


def test_run_writes_one_row_per_configuration_and_resumes(tmp_path, monkeypatch):
    monkeypatch.setattr(mechanism, "SYNTHETIC_M", 40)
    monkeypatch.setattr(mechanism, "SYNTHETIC_TEST", 50)
    config = {"split": "dev", "K": 2, "M": 3, "methods": ["rf", "extratrees"]}
    mechanism.run_unit("waveform", config, tmp_path)
    rows = list(csv.DictReader((tmp_path / "summary" / "waveform.csv").open()))
    expected = sum(len(mechanism.configurations(m, 21)) for m in config["methods"])
    assert len(rows) == expected
    assert {r["split"] for r in rows} == {"dev"}
    assert all(0 <= float(r["val_acc"]) <= 1 for r in rows)

    mechanism.run_unit("waveform", config, tmp_path)  # nothing left to do
    assert len(list(csv.DictReader((tmp_path / "summary" / "waveform.csv").open()))) == expected

    # Losing the summary keeps the per-forest statistics; the rows are rebuilt from them.
    first = {(r["method"], r["config"]): (r["V_M"], r["val_acc"]) for r in rows}
    (tmp_path / "summary" / "waveform.csv").unlink()
    mechanism.run_unit("waveform", config, tmp_path)
    again = list(csv.DictReader((tmp_path / "summary" / "waveform.csv").open()))
    assert {(r["method"], r["config"]): (r["V_M"], r["val_acc"]) for r in again} == first


def test_missing_class_in_a_training_set_gets_a_zero_column():
    X = np.array([[0.0], [1.0], [2.0], [3.0]], dtype=np.float32)
    y = np.array([0, 0, 2, 2])
    proba, classes, _, _ = mechanism.fit_forest("rf", {"max_features": 1}, X, y, 0, 2)
    assert list(classes) == [0, 2]
    full = mechanism.on_unit_classes(proba(X), classes, 3)
    assert full.shape == (2, 4, 3)
    np.testing.assert_array_equal(full[..., 1], 0)
    np.testing.assert_array_equal(full[..., [0, 2]], proba(X))


def test_an_exploratory_config_can_replace_the_family_grid():
    grid = [("max", 0.5, None), ("weight", 0.01, None)]
    configs = mechanism.configurations("family", 9, grid)
    assert [p["T"] for _, p in configs] == [0.5, 0.01]
    assert all(p["max_features"] == 3 for _, p in configs)
    assert len(mechanism.configurations("family", 9)) == len(mechanism.FAMILY)


def test_a_replicate_uses_other_training_sets_and_forest_seeds(tmp_path, monkeypatch):
    monkeypatch.setattr(mechanism, "SYNTHETIC_M", 40)
    monkeypatch.setattr(mechanism, "SYNTHETIC_TEST", 50)
    seeds = []
    fit = mechanism.fit_forest

    def spy(method, params, X, y, seed, M):
        seeds.append(seed)
        return fit(method, params, X, y, seed, M)

    monkeypatch.setattr(mechanism, "fit_forest", spy)
    unit = mechanism.Unit("twonorm", "dev", K=2, first=20)
    assert list(unit.ks) == [20, 21]
    np.testing.assert_array_equal(
        unit.training_set(20)[0], mechanism.Unit("twonorm", "dev", K=21).training_set(20)[0]
    )
    mechanism.run_configuration(unit, "rf", {"max_features": 1}, 2)
    assert seeds == [1020, 1021]


def test_local_maxima_method_is_the_family_grid_with_the_flag():
    fam = mechanism.configurations("family", 9)
    lm = mechanism.configurations("local_maxima", 9)
    assert [label for label, _ in fam] == [label for label, _ in lm]
    assert all(p["local_maxima"] for _, p in lm) and not any(p["local_maxima"] for _, p in fam)
    X = np.random.default_rng(0).normal(size=(60, 3)).astype(np.float32)
    y = (X[:, 0] > 0).astype(np.intp)
    proba, *_ = mechanism.fit_forest("local_maxima", lm[0][1], X, y, 0, 3)
    assert proba(X).shape == (3, 60, 2)


def test_top_p_control_is_the_flat_draw_with_the_calibrated_top_p():
    ctrl = mechanism.configurations("top_p_control", 9)
    assert [label for label, _ in ctrl] == [
        "max:T=0.3:top_p=0.65",
        "max:T=1.0:top_p=0.4",
        "max:T=2.0:top_p=0.35",
    ]
    assert not any(p["local_maxima"] for _, p in ctrl)
    X = np.random.default_rng(0).normal(size=(60, 3)).astype(np.float32)
    y = (X[:, 0] > 0).astype(np.intp)
    proba, *_ = mechanism.fit_forest("top_p_control", ctrl[0][1], X, y, 0, 3)
    assert proba(X).shape == (3, 60, 2)


def test_an_out_dir_refuses_another_k_m_or_replicate(tmp_path, monkeypatch):
    monkeypatch.setattr(mechanism, "SYNTHETIC_M", 40)
    monkeypatch.setattr(mechanism, "SYNTHETIC_TEST", 50)
    config = {"split": "dev", "K": 2, "M": 3, "methods": ["rf"]}
    mechanism.run_unit("waveform", config, tmp_path)
    for change in ({"K": 3}, {"M": 4}, {"first_k": 20}):
        with pytest.raises(ValueError, match="holds a run"):
            mechanism.run_unit("waveform", {**config, **change}, tmp_path)


def test_a_summary_with_other_columns_is_not_appended_to(tmp_path, monkeypatch):
    monkeypatch.setattr(mechanism, "SYNTHETIC_M", 40)
    monkeypatch.setattr(mechanism, "SYNTHETIC_TEST", 50)
    old = tmp_path / "summary" / "waveform.csv"
    old.parent.mkdir(parents=True)
    old.write_text("unit,split,method,config,V_M\n")
    with pytest.raises(ValueError, match="other columns"):
        mechanism.run_unit(
            "waveform", {"split": "dev", "K": 2, "M": 3, "methods": ["rf"]}, tmp_path
        )


def test_family_labels_do_not_depend_on_how_numbers_are_written():
    a = mechanism.configurations("family", 9, family=[("max", 1, None), ("max", 0.3, 0.9)])
    b = mechanism.configurations("family", 9, family=[("max", 1.0, None), ("max", 0.3, 0.9)])
    assert [label for label, _ in a] == [label for label, _ in b]
    assert a[0][0] == "max:T=1.0:top_p=None"

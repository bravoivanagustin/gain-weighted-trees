"""Smoke test for benchmarks/bench_fit.py: it runs and prints every case.

Times are not asserted here; shared CI runners are too noisy for that (spec 01, §8).
"""

import importlib.util
from pathlib import Path

BENCH = Path(__file__).resolve().parents[1] / "benchmarks" / "bench_fit.py"


def load_bench():
    spec = importlib.util.spec_from_file_location("bench_fit", BENCH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_bench_fit_runs_and_prints_every_case(capsys):
    status = load_bench().main(["--repeats", "1", "--predict-rows", "1000"])
    out = capsys.readouterr().out
    assert status in (0, 1)
    for name in ("fit breast_cancer", "fit make_classification", "predict 1000 rows"):
        assert name in out

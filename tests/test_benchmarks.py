"""Smoke test for benchmarks/bench_fit.py: it runs and prints a timing row for every case.

Targets are not checked here: ``--quick`` uses small data, and shared CI runners are too
noisy for timings anyway (spec 01, §8; decision 0007).
"""

import importlib.util
import math
from pathlib import Path

BENCH = Path(__file__).resolve().parents[1] / "benchmarks" / "bench_fit.py"


def load_bench():
    spec = importlib.util.spec_from_file_location("bench_fit", BENCH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_bench_fit_quick_prints_a_timing_row_for_every_case(capsys):
    status = load_bench().main(["--repeats", "1", "--quick"])
    out = capsys.readouterr().out
    assert status == 0
    for name in ("fit breast_cancer", "fit make_classification (500x20)", "predict 1000 rows"):
        row = next(line for line in out.splitlines() if line.startswith(name))
        ours, ref = (float(v) for v in row[38:].split()[:2])
        assert math.isfinite(ours) and ours >= 0
        assert math.isfinite(ref) and ref >= 0

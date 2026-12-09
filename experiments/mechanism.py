"""Runner of the measurement protocol (docs/project/04-design.md, decision 0016).

For one unit (a dataset of experiments/datasets.csv or a synthetic generator) and the
chosen methods, it trains K forests of M trees per configuration, one per training set
L_k, evaluates every tree on the fixed test set and keeps, per forest, the output of
``forest_decomposition.forest_stats``. Each configuration becomes one row of
``summary/<unit>.csv`` with the quantities of ``forest_decomposition.summarize`` (one
file per unit, so several processes can share OUT_DIR).

    uv run python experiments/mechanism.py CONFIG OUT_DIR --unit diabetes [--unit ...]

CONFIG (JSON) fixes K, M, the methods and the split; the grids are those of the design's
Shared setup. An exploratory config may replace the family's grid with ``"family":
[[scale, T, top_p], ...]``, and ``"first_k": 20`` runs a replicate on L_20 … L_39 (forest
seeds 1020 …) to measure seed noise. The run is resumable: a configuration whose ``.npz`` already exists in
OUT_DIR is read back, not trained again. Held-out datasets are refused unless the
config says ``"split": "heldout"`` (confirmatory run only).
"""

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "experiments"))

import datasets  # noqa: E402
import synthetic  # noqa: E402
from forest_decomposition import check_identities, forest_stats, summarize  # noqa: E402

from gwtree import (  # noqa: E402
    DietterichSelector,
    GainWeightedSelector,
    MultinomialSelector,
    RandomForestClassifier,
)

N_MAX = 5000
TEST_FRACTION = 1 / 3
FOREST_SEED_OFFSET = 1000  # forest seed of L_k is 1000 + k, the same for every method
SYNTHETIC_M = 300
SYNTHETIC_TEST = 3000
SYNTHETIC_EVAL_OFFSET = 10_000  # evaluation seeds are >= 10 000, development seeds below
SYNTHETIC_TEST_SEED = 9_999  # development test set; evaluation uses 10 000 + 9 999
SYNTHETIC_VALIDATION_SEED = 5_000  # V_k uses offset + 5 000 + k (0023)

DIETTERICH_K = (2, 3, 5, 7, 10, 15, 20, 30, 50, 70, 100, 200)
MULTINOMIAL_B = (0.3, 1, 2, 3, 5, 10, 20, 30, 50, 100, 200, 300)
FAMILY = (  # 0020: the range where the family spans the competitors' rho (E003, E004)
    [("max", t, None) for t in (0.03, 0.1, 0.3, 0.5, 1.0, 2.0)]
    + [("max", t, 0.9) for t in (0.3, 1.0)]
    + [("weight", t, None) for t in (0.001, 0.003, 0.01, 0.03)]
)
# 0022: flat draw with the top-p that keeps as many candidates as local maxima (E007)
TOP_P_CONTROL = [("max", 0.3, 0.65), ("max", 1.0, 0.4), ("max", 2.0, 0.35)]
METHODS = (
    "rf",
    "extratrees",
    "dietterich",
    "multinomial",
    "family",
    "local_maxima",
    "top_p_control",
)
SUMMARY_FIELDS = (
    "unit",
    "split",
    "method",
    "config",
    "V_M",
    "W",
    "v_L",
    "sigma2",
    "rho",
    "tree_brier",
    "tree_err01",
    "forest_brier",
    "forest_acc",
    "val_acc",
    "leaves",
    "depth",
    "n_trees",
    "n_forests",
    "seconds",
)


# ------------------------------------------------------------------ grids


def max_features_grid(d):
    """m(d) of the Shared setup: the distinct values, clipped to [1, d]."""
    r = math.sqrt(d)
    raw = [1, r / 4, r / 2, r, 2 * r, d / 8, d / 4, 3 * d / 8, d / 2, 5 * d / 8, 3 * d / 4, d]
    return sorted({min(max(1, math.ceil(v)), d) for v in raw})


def configurations(method, d, family=None):
    """``(label, params)`` of every configuration of ``method`` for d features.

    ``family`` replaces the design's grid of the family (exploratory runs only).
    """
    sqrt_d = math.ceil(math.sqrt(d))
    if method in ("rf", "extratrees"):
        return [(f"mf={m}", {"max_features": m}) for m in max_features_grid(d)]
    if method == "dietterich":
        return [(f"k={k}", {"max_features": sqrt_d, "k": k}) for k in DIETTERICH_K]
    if method == "multinomial":
        return [(f"b={b}", {"max_features": sqrt_d, "b": b}) for b in MULTINOMIAL_B]
    if method in ("family", "local_maxima", "top_p_control"):  # Q3 (0021, 0022)
        grid = TOP_P_CONTROL if method == "top_p_control" else FAMILY if family is None else family
        return [
            (
                f"{s}:T={float(t)}:top_p={None if p is None else float(p)}",
                {
                    "max_features": sqrt_d,
                    "scale": s,
                    "T": t,
                    "top_p": p,
                    "local_maxima": method == "local_maxima",
                },
            )
            for s, t, p in grid
        ]
    raise ValueError(f"unknown method {method!r}")


# ------------------------------------------------------------------ data


class Unit:
    """Training sets L_first … L_{first+K-1}, their validation sets V_k and the fixed test
    set of one unit. V_k is the pool minus L_k (m rows); for a synthetic unit it is m
    fresh points (0023). It is used only to choose configurations, never in the metrics.

    ``first`` > 0 gives a replicate on training sets disjoint in k from the default run
    (used to measure seed noise); the test set does not change.
    """

    def __init__(self, name, split, K, first=0):
        self.name, self.K, self.ks = name, K, range(first, first + K)
        if name in synthetic.GENERATORS:
            self._synthetic(name, split)
        else:
            self._real(name, split)

    def _synthetic(self, name, split):
        offset = SYNTHETIC_EVAL_OFFSET if split == "heldout" else 0
        self.generate = synthetic.GENERATORS[name]
        self.offset = offset
        self.X_test, self.y_test = self.generate(
            SYNTHETIC_TEST, np.random.default_rng(offset + SYNTHETIC_TEST_SEED)
        )
        self.n_classes = 3 if name == "waveform" else 2
        self.d = self.X_test.shape[1]
        self.m = SYNTHETIC_M
        self.split = "dev" if split != "heldout" else "eval"

    def _real(self, name, split):
        rows = list(csv.DictReader(datasets.LIST.open()))
        row = next((r for r in rows if r["name"] == name), None)
        if row is None:
            raise ValueError(f"{name!r} is neither a synthetic generator nor a listed dataset")
        if row["split"] != split:
            raise ValueError(
                f"{name} is a {row['split']} dataset but the config says split={split!r}"
            )
        X, y = datasets.load(int(row["did"]))
        if len(y) > N_MAX:  # stratified subsample, seed 0 (0015)
            X, _, y, _ = train_test_split(X, y, train_size=N_MAX, stratify=y, random_state=0)
        self.n_classes = int(row["classes"])
        X_pool, self.X_test, y_pool, self.y_test = train_test_split(
            X, y, test_size=TEST_FRACTION, stratify=y, random_state=0
        )
        self.X_pool, self.y_pool = X_pool, y_pool
        self.m = len(y_pool) // 2
        self.d = X.shape[1]
        self.split = "dev" if split == "dev" else "eval"

    def training_set(self, k):
        """L_k: m rows drawn with seed k (uniform, without replacement from the pool)."""
        if hasattr(self, "generate"):
            return self.generate(self.m, np.random.default_rng(self.offset + k))
        idx = self._training_rows(k)
        return self.X_pool[idx], self.y_pool[idx]

    def _training_rows(self, k):
        return np.random.default_rng(k).choice(len(self.y_pool), size=self.m, replace=False)

    def validation_set(self, k):
        """V_k: the pool rows outside L_k, or m fresh synthetic points (0023)."""
        if hasattr(self, "generate"):
            seed = self.offset + SYNTHETIC_VALIDATION_SEED + k
            return self.generate(self.m, np.random.default_rng(seed))
        out = np.ones(len(self.y_pool), dtype=bool)
        out[self._training_rows(k)] = False
        return self.X_pool[out], self.y_pool[out]


# ------------------------------------------------------------------ forests


def fit_forest(method, params, X, y, seed, M):
    """Fitted forest of ``method``: ``(tree_proba function, classes_, leaves, depth)``.

    The function gives the trees' probabilities over ``classes_``, shape (M, n, C_L).
    """
    if method == "extratrees":
        forest = ExtraTreesClassifier(
            n_estimators=M,
            max_features=params["max_features"],
            bootstrap=False,
            random_state=seed,
            n_jobs=1,
        ).fit(X, y)
        trees = forest.estimators_
        leaves = [t.tree_.n_leaves for t in trees]
        depth = [t.tree_.max_depth for t in trees]

        def proba(X_test):
            return np.stack([t.predict_proba(X_test) for t in trees])

        return proba, forest.classes_, leaves, depth

    selector = None
    if method == "dietterich":
        selector = DietterichSelector(k=params["k"])
    elif method == "multinomial":
        selector = MultinomialSelector(b1=params["b"], b2=params["b"])
    elif method in ("family", "local_maxima", "top_p_control"):
        selector = GainWeightedSelector(
            temperature=params["T"],
            top_p=params["top_p"],
            scale=params["scale"],
            local_maxima=params.get("local_maxima", False),
        )
    forest = RandomForestClassifier(
        n_estimators=M,
        max_features=params["max_features"],
        random_state=seed,
        selector=selector,
    ).fit(X, y)
    trees = forest.estimators_
    leaves = [t.get_n_leaves() for t in trees]
    depth = [t.get_depth() for t in trees]
    return forest.tree_proba, forest.classes_, leaves, depth


def on_unit_classes(proba, classes, n_classes):
    """Probabilities over every class of the unit; a class missing from L_k gets zeros."""
    full = np.zeros(proba.shape[:-1] + (n_classes,))
    full[..., np.asarray(classes, dtype=np.intp)] = proba
    return full


def run_configuration(unit, method, params, M):
    """Per-forest statistics of one configuration over the K training sets."""
    stats = []
    for k in unit.ks:
        X, y = unit.training_set(k)
        proba, classes, leaves, depth = fit_forest(method, params, X, y, FOREST_SEED_OFFSET + k, M)
        p = on_unit_classes(proba(unit.X_test), classes, unit.n_classes)
        s = forest_stats(p, unit.y_test, leaves=leaves, depth=depth)
        X_val, y_val = unit.validation_set(k)
        f_val = on_unit_classes(proba(X_val), classes, unit.n_classes).mean(axis=0)
        s["val_acc"] = float((f_val.argmax(axis=1) == y_val).mean())
        stats.append(s)
    return stats


def save_stats(path, stats):
    np.savez_compressed(
        path,
        forest_proba=np.stack([s["forest_proba"] for s in stats]).astype(np.float64),
        within_var=np.stack([s["within_var"] for s in stats]),
        tree_brier=np.stack([s["tree_brier"] for s in stats]),
        tree_err01=np.stack([s["tree_err01"] for s in stats]),
        leaves=np.array([s["leaves"] for s in stats]),
        depth=np.array([s["depth"] for s in stats]),
        val_acc=np.array([s.get("val_acc", np.nan) for s in stats]),
        n_trees=stats[0]["n_trees"],
    )


def load_stats(path):
    with np.load(path) as f:
        val = f["val_acc"] if "val_acc" in f else np.full(len(f["leaves"]), np.nan)
        return [
            {
                "forest_proba": f["forest_proba"][k],
                "within_var": f["within_var"][k],
                "tree_brier": f["tree_brier"][k],
                "tree_err01": f["tree_err01"][k],
                "leaves": float(f["leaves"][k]),
                "depth": float(f["depth"][k]),
                "val_acc": float(val[k]),
                "n_trees": int(f["n_trees"]),
            }
            for k in range(len(f["leaves"]))
        ]


# ------------------------------------------------------------------ main


def _safe(label):
    return label.replace("=", "").replace(":", "_")


def check_run_config(config, out_dir):
    """Resuming reuses results by (unit, method, config) only, so an OUT_DIR belongs to one
    split, K, M and first_k: stamp them on first use and refuse another combination."""
    stamp = {key: config.get(key) for key in ("split", "K", "M")}
    stamp["first_k"] = config.get("first_k", 0)
    path = out_dir / "run_config.json"
    if path.exists():
        old = json.loads(path.read_text())
        if old != stamp:
            raise ValueError(f"{out_dir} holds a run with {old}, not {stamp}")
    else:
        out_dir.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(stamp))


def run_unit(name, config, out_dir):
    unit = Unit(name, config["split"], config["K"], config.get("first_k", 0))
    M = config["M"]
    family = [tuple(c) for c in config["family"]] if "family" in config else None
    check_run_config(config, out_dir)
    summary_path = out_dir / "summary" / f"{name}.csv"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if summary_path.exists():
        with summary_path.open() as f:
            reader = csv.DictReader(f)
            if tuple(reader.fieldnames or ()) != SUMMARY_FIELDS:
                raise ValueError(f"{summary_path} has other columns; resume it with its own code")
            done = {(r["unit"], r["method"], r["config"]) for r in reader}
    print(f"{name}: d={unit.d} m={unit.m} test={len(unit.y_test)} classes={unit.n_classes}")
    for method in config["methods"]:
        for label, params in configurations(method, unit.d, family):
            if (name, method, label) in done:
                continue
            npz = out_dir / "stats" / name / method / f"{_safe(label)}.npz"
            start = time.perf_counter()
            if npz.exists():
                stats = load_stats(npz)
                seconds = float("nan")  # trained in an earlier run; its time is in that log
            else:
                stats = run_configuration(unit, method, params, M)
                npz.parent.mkdir(parents=True, exist_ok=True)
                save_stats(npz, stats)
                seconds = time.perf_counter() - start
            row = summarize(stats, unit.y_test)
            check_identities(row)
            row["val_acc"] = float(np.mean([s["val_acc"] for s in stats]))
            row.update(unit=name, split=unit.split, method=method, config=label, seconds=seconds)
            new = not summary_path.exists()
            with summary_path.open("a", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS, extrasaction="ignore")
                if new:
                    writer.writeheader()
                writer.writerow(row)
            print(
                f"  {method:<11} {label:<26} rho={row['rho']:.3f} tree_brier="
                f"{row['tree_brier']:.4f} V_M={row['V_M']:.5f} acc={row['forest_acc']:.4f} "
                f"({seconds:.0f} s)",
                flush=True,
            )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--unit", action="append", required=True)
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text())
    unknown = set(config["methods"]) - set(METHODS)
    if unknown:
        parser.error(f"unknown methods {sorted(unknown)}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name in args.unit:
        run_unit(name, config, args.out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())

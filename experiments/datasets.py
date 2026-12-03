"""Dataset selection, dev/held-out assignment and download (docs/project/03-data.md).

The selection uses only OpenML metadata (sizes, types, missing values) and the dataset
descriptions, never a model's score. It is fixed before any forest is trained.

    uv run python experiments/datasets.py snapshot   # refresh the OpenML-CC18 metadata (network)
    uv run python experiments/datasets.py select     # criteria + assignment -> experiments/datasets.csv
    uv run python experiments/datasets.py fetch      # download into data/openml/, fill the hashes

``select`` reads the snapshot committed in ``docs/project/data-reports/``, so it gives the
same list on any machine. ``fetch`` checks each download against the hash in
``experiments/datasets.csv`` once it is filled.
"""

import argparse
import csv
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = ROOT / "docs/project/data-reports/openml-cc18-metadata.json"
LIST = ROOT / "experiments/datasets.csv"
DATA = ROOT / "data/openml"

SUITE = 99  # OpenML-CC18
N_MAX = 5000  # rows used by the cross-validation protocol (group B); larger sets are subsampled
MECHANISM_MIN_ROWS = 5000  # real datasets large enough for the bias-variance pool (group A)
DEV_FRACTION = 1 / 3
ASSIGNMENT_SEED = 20261203  # fixed before drawing; the date the criteria were written

# Datasets that pass the metadata filters but have a documented problem, with the source.
EXCLUDED = {
    11: "balance-scale: artificial (errata in Bischl et al., OpenML benchmarking suites)",
    554: "mnist_784: needs grouping by writer (errata in Bischl et al.)",
    41027: "jungle_chess_2pcs_raw_endgame_complete: deterministic target, a game "
    "(criterion of Grinsztajn et al., 2022)",
    1487: "ozone-level-8hr: daily series 1998-2004, rows are not i.i.d.",
    1497: "wall-robot-navigation: consecutive sensor readings at 9 Hz along 4 laps",
    4538: "GesturePhaseSegmentationProcessed: frames from 7 videos",
}

QUALITIES = (
    "NumberOfInstances",
    "NumberOfFeatures",
    "NumberOfClasses",
    "NumberOfMissingValues",
    "NumberOfSymbolicFeatures",
    "MinorityClassSize",
    "MajorityClassSize",
)

FIELDS = (
    "did",
    "name",
    "version",
    "n",
    "d",
    "classes",
    "minority",
    "group",
    "split",
    "n_used",
    "sha256",
)


def _get_json(url):
    with urllib.request.urlopen(url, timeout=120) as response:
        return json.load(response)


def snapshot(_args):
    """Download the suite's metadata and write it to SNAPSHOT."""
    api = "https://www.openml.org/api/v1/json"
    ids = _get_json(f"{api}/study/{SUITE}")["study"]["data"]["data_id"]
    listed = _get_json(f"{api}/data/list/data_id/{','.join(map(str, ids))}/limit/1000")
    rows = []
    for item in listed["data"]["dataset"]:
        q = {x["name"]: x.get("value") for x in item.get("quality", [])}
        rows.append(
            {
                "did": int(item["did"]),
                "name": item["name"],
                "version": int(item["version"]),
                **{k: int(float(q[k])) for k in QUALITIES},
            }
        )
    rows.sort(key=lambda r: (r["NumberOfInstances"], r["did"]))
    SNAPSHOT.parent.mkdir(parents=True, exist_ok=True)
    SNAPSHOT.write_text(json.dumps({"suite": SUITE, "datasets": rows}, indent=1) + "\n")
    print(f"{len(rows)} datasets -> {SNAPSHOT.relative_to(ROOT)}")


def reasons(row):
    """Why a dataset of the suite is left out; empty if it is kept."""
    n, d = row["NumberOfInstances"], row["NumberOfFeatures"] - 1
    out = []
    if row["NumberOfSymbolicFeatures"] != 1:  # the target is the only nominal column
        out.append("categorical features")
    if row["NumberOfMissingValues"] > 0:
        out.append("missing values")
    if d / min(n, N_MAX) >= 0.1:
        out.append(f"d/n >= 1/10 with n capped at {N_MAX}")
    if row["did"] in EXCLUDED:
        out.append(EXCLUDED[row["did"]])
    return out


def select(_args):
    rows = json.loads(SNAPSHOT.read_text())["datasets"]
    kept, dropped = [], []
    for row in rows:
        (dropped if reasons(row) else kept).append(row)
    for row in dropped:
        print(f"  out {row['did']:>6} {row['name']:<40} {'; '.join(reasons(row))}")

    previous = {}
    if LIST.exists():
        previous = {int(r["did"]): r["sha256"] for r in csv.DictReader(LIST.open())}

    # The assignment is stratified by group, so both groups have dev and held-out datasets.
    rng = np.random.default_rng(ASSIGNMENT_SEED)
    out = []
    for group in ("A", "B"):
        members = [
            r for r in kept if (r["NumberOfInstances"] >= MECHANISM_MIN_ROWS) == (group == "A")
        ]
        members.sort(key=lambda r: r["did"])
        order = rng.permutation(len(members))
        n_dev = round(len(members) * DEV_FRACTION)
        dev = {members[i]["did"] for i in order[:n_dev]}
        for r in members:
            n = r["NumberOfInstances"]
            out.append(
                {
                    "did": r["did"],
                    "name": r["name"],
                    "version": r["version"],
                    "n": n,
                    "d": r["NumberOfFeatures"] - 1,
                    "classes": r["NumberOfClasses"],
                    "minority": r["MinorityClassSize"],
                    "group": group,
                    "split": "dev" if r["did"] in dev else "heldout",
                    "n_used": min(n, N_MAX),
                    "sha256": previous.get(r["did"], ""),
                }
            )
    out.sort(key=lambda r: (r["group"], r["split"], r["did"]))
    _write(out)
    for split in ("dev", "heldout"):
        names = [f"{r['name']} ({r['group']})" for r in out if r["split"] == split]
        print(f"\n{split}: {len(names)}\n  " + "\n  ".join(names))


def _write(rows):
    with LIST.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def arrays_sha256(X, y):
    """Hash of the arrays as the experiments read them (float32 X, intp-coded y)."""
    h = hashlib.sha256()
    for a in (np.ascontiguousarray(X, dtype=np.float32), np.ascontiguousarray(y, dtype=np.int64)):
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def fetch(_args):
    from sklearn.datasets import fetch_openml

    rows = list(csv.DictReader(LIST.open()))
    DATA.mkdir(parents=True, exist_ok=True)
    failed = False
    for row in rows:
        bunch = fetch_openml(
            data_id=int(row["did"]),
            data_home=str(DATA / "cache"),
            as_frame=False,
            parser="liac-arff",
        )
        X = np.asarray(bunch.data, dtype=np.float32)
        classes, y = np.unique(np.asarray(bunch.target), return_inverse=True)
        digest = arrays_sha256(X, y)
        if row["sha256"] and row["sha256"] != digest:
            print(f"HASH MISMATCH {row['name']}: {digest[:16]} != {row['sha256'][:16]}")
            failed = True
            continue
        row["sha256"] = digest
        np.savez(DATA / f"{row['did']}.npz", X=X, y=y, classes=classes.astype(str))
        print(f"{row['did']:>6} {row['name']:<36} {X.shape} {digest[:16]}")
    _write(rows)
    return 1 if failed else 0


def load(did):
    """``(X, y)`` of a fetched dataset, checked against its hash in experiments/datasets.csv."""
    row = next(r for r in csv.DictReader(LIST.open()) if int(r["did"]) == did)
    with np.load(DATA / f"{did}.npz") as f:
        X, y = f["X"], f["y"].astype(np.intp)
    if arrays_sha256(X, y) != row["sha256"]:
        raise ValueError(f"dataset {did} does not match its hash; run `fetch` again")
    return X, y


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("snapshot", "select", "fetch"):
        sub.add_parser(name)
    args = parser.parse_args(argv)
    return {"snapshot": snapshot, "select": select, "fetch": fetch}[args.command](args) or 0


if __name__ == "__main__":
    sys.exit(main())

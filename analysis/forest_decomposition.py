"""Variance, correlation and error of a forest configuration (docs/project/04-design.md).

The runner calls ``forest_stats`` once per forest (one training set L_k), with the
probabilities of every tree on the fixed test set, and keeps only its small output.
``summarize`` combines the K forests of one configuration into the quantities of the
design's Notation: V_M, v_L, sigma^2, rho, tree and forest error.

    uv run python analysis/forest_decomposition.py --self-test   # dry run, synthetic data
"""

import argparse
import sys

import numpy as np


def forest_stats(tree_proba, y, leaves=None, depth=None):
    """Per-forest statistics from the trees' probabilities on the test set.

    ``tree_proba`` has shape (M, n_test, C); ``y`` holds class indices (n_test,).
    Returns a dict of small arrays, enough to rebuild every quantity of the design.
    """
    tree_proba = np.asarray(tree_proba, dtype=np.float64)
    M, n, C = tree_proba.shape
    if M < 2:
        raise ValueError("a forest needs at least two trees to estimate its inner variance")
    onehot = np.eye(C)[y]
    forest = tree_proba.mean(axis=0)
    within = ((tree_proba - forest) ** 2).sum(axis=2).sum(axis=0) / (M - 1)
    tree_brier = ((tree_proba - onehot) ** 2).sum(axis=2).mean(axis=0)
    tree_err01 = (tree_proba.argmax(axis=2) != y).mean(axis=0)
    out = {
        "forest_proba": forest,
        "within_var": within,
        "tree_brier": tree_brier,
        "tree_err01": tree_err01,
        "n_trees": M,
    }
    if leaves is not None:
        out["leaves"] = float(np.mean(leaves))
    if depth is not None:
        out["depth"] = float(np.mean(depth))
    return out


def summarize(stats, y):
    """Combine the per-forest statistics of one configuration (K forests, same test set)."""
    K = len(stats)
    if K < 2:
        raise ValueError("the variance between forests needs at least two training sets")
    M = stats[0]["n_trees"]
    if any(s["n_trees"] != M for s in stats):
        raise ValueError("every forest of a configuration must have the same number of trees")
    F = np.stack([s["forest_proba"] for s in stats])  # (K, n, C)
    onehot = np.eye(F.shape[2])[y]
    between = ((F - F.mean(axis=0)) ** 2).sum(axis=2).sum(axis=0) / (K - 1)  # B(x)
    V = float(between.mean())
    W = float(np.mean([s["within_var"].mean() for s in stats]))
    v_L = V - W / M
    sigma2 = v_L + W
    row = {
        "V_M": V,
        "W": W,
        "v_L": v_L,
        "sigma2": sigma2,
        "rho": v_L / sigma2 if sigma2 > 0 else float("nan"),
        "tree_brier": float(np.mean([s["tree_brier"].mean() for s in stats])),
        "tree_err01": float(np.mean([s["tree_err01"].mean() for s in stats])),
        "forest_brier": float(((F - onehot) ** 2).sum(axis=2).mean()),
        "forest_acc": float((F.argmax(axis=2) == y).mean()),
        "n_trees": M,
        "n_forests": K,
    }
    for key in ("leaves", "depth"):
        if all(key in s for s in stats):
            row[key] = float(np.mean([s[key] for s in stats]))
    return row


def check_identities(row, atol=1e-10):
    """The two identities of the design's Notation; raises if either fails."""
    M = row["n_trees"]
    rho, s2 = row["rho"], row["sigma2"]
    variance = rho * s2 + (1 - rho) * s2 / M
    if not np.isclose(variance, row["V_M"], rtol=0, atol=atol):
        raise AssertionError(f"V_M = {row['V_M']} but rho*s2 + (1-rho)*s2/M = {variance}")
    brier = row["tree_brier"] - (M - 1) / M * row["W"]
    if not np.isclose(brier, row["forest_brier"], rtol=0, atol=atol):
        raise AssertionError(f"forest Brier {row['forest_brier']} != tree Brier - W = {brier}")


def _simulate(rng, K, M, n, C, shared, noise):
    """Tree probabilities with a training-set effect (``shared``) and a seed effect."""
    y = rng.integers(0, C, n)
    base = rng.normal(size=(n, C)) + 2 * np.eye(C)[y]
    stats = []
    for _ in range(K):
        mean_L = base + shared * rng.normal(size=(n, C))
        logits = mean_L + noise * rng.normal(size=(M, n, C))
        p = np.exp(logits - logits.max(axis=2, keepdims=True))
        p /= p.sum(axis=2, keepdims=True)
        stats.append(forest_stats(p, y, leaves=rng.integers(10, 50, M), depth=[5] * M))
    return summarize(stats, y)


def self_test():
    rng = np.random.default_rng(0)
    rows = {}
    for label, shared, noise in [("mostly L", 1.0, 0.2), ("mostly seed", 0.2, 1.0)]:
        row = _simulate(rng, K=20, M=100, n=300, C=3, shared=shared, noise=noise)
        check_identities(row)
        rows[label] = row
        print(
            f"{label:<12} V_M={row['V_M']:.5f} sigma2={row['sigma2']:.4f} rho={row['rho']:.3f} "
            f"tree_brier={row['tree_brier']:.4f} forest_brier={row['forest_brier']:.4f} "
            f"acc={row['forest_acc']:.3f}"
        )
    # Where the training set dominates, trees are more correlated.
    assert rows["mostly L"]["rho"] > 0.8 > 0.3 > rows["mostly seed"]["rho"]
    print("identities hold; rho orders the two regimes as expected")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--self-test", action="store_true", help="dry run on synthetic data")
    args = parser.parse_args(argv)
    if args.self_test:
        return self_test()
    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())

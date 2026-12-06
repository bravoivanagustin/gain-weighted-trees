"""Top-p that keeps as many candidates as the local maxima filter (Q3 control, 0022).

On development units only, grows forests with the local maxima variant and, at every
node where it samples, records the flat draw's probability mass held by its n most
probable candidates, n being the number of candidates the local maxima filter keeps.
That mass is the top-p that keeps n candidates in that node. Looks at candidates and
gains only, never at errors or rho.

    uv run python experiments/calibrate_top_p.py --units pendigits phoneme ... --out runs/E007
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from mechanism import Unit

from gwtree import GainWeightedSelector, RandomForestClassifier

TEMPERATURES = (0.3, 1.0, 2.0)  # the max-scale temperatures where top-p changes the draw
N_TREES = 10


class Recorder(GainWeightedSelector):
    def __init__(self, temperature, log):
        super().__init__(temperature=temperature, local_maxima=True)
        self.log = log

    def select(self, candidates, rng):
        p_lm = self.probabilities(candidates)
        p_flat = GainWeightedSelector(temperature=self.temperature).probabilities(candidates)
        n = int(np.count_nonzero(p_lm))
        n_flat = int(np.count_nonzero(p_flat))
        if n_flat > 1:
            mass = float(np.sort(p_flat)[::-1][:n].sum())
            self.log.append((n, n_flat, mass))
        return super().select(candidates, rng)

    def __sklearn_clone__(self):  # keep the shared log across the forest's clones
        return self


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--units", nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    result = {}
    for name in args.units:
        unit = Unit(name, "dev", K=1)
        X, y = unit.training_set(0)
        mf = math.ceil(math.sqrt(unit.d))
        result[name] = {}
        for t in TEMPERATURES:
            log = []
            RandomForestClassifier(
                n_estimators=N_TREES, max_features=mf, random_state=1000, selector=Recorder(t, log)
            ).fit(X, y)
            n, n_flat, mass = map(np.array, zip(*log, strict=True))
            result[name][str(t)] = {
                "nodes": len(log),
                "kept_fraction_median": float(np.median(n / n_flat)),
                "mass_median": float(np.median(mass)),
                "mass_q25": float(np.quantile(mass, 0.25)),
                "mass_q75": float(np.quantile(mass, 0.75)),
            }
            r = result[name][str(t)]
            print(
                f"{name:<28} T={t:<4} nodes={r['nodes']:>6} kept={r['kept_fraction_median']:.2f} "
                f"top-p median {r['mass_median']:.3f} [{r['mass_q25']:.3f}, {r['mass_q75']:.3f}]",
                flush=True,
            )
    (args.out / "top_p_calibration.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

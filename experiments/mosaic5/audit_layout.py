"""Matched execution profiles, including the a priori 1.25x/−1pp test for p05."""
from itertools import product
from pathlib import Path
import json
import sys

import numpy as np

from audit_grid import load_grid, paired, require, BRANCHES


def comparison(grid, left, right):
    rows = []
    for a, b in zip(left, right, strict=True):
        require(set(grid[a]) == set(grid[b]), "different keys")
        for k, ca in grid[a].items():
            cb = grid[b][k]
            paired(ca, cb)
            x, y = ca["job"], cb["job"]
            require(x["source"] == y["source"] and x["steps"] == y["steps"] == 160, "config")
            with np.load(ca["path"]) as aa, np.load(cb["path"]) as bb:
                error = float(np.abs(aa["logits"] - bb["logits"]).max())
            rows.append((x["fit_s"], y["fit_s"], int(x["map_sha"] != y["map_sha"]),
                         int((ca["pred"] != cb["pred"]).sum()), ca["count"], cb["count"], error))
    a, b, maps, changed, old, new, maximum = np.asarray(rows).T
    require((a > 0).all() and (b > 0).all(), "invalid time")
    return dict(pairs=len(rows), base_median=float(np.median(a)), candidate_median=float(np.median(b)),
                median_ratio=float(np.median(a/b)), map_mismatches=int(maps.sum()),
                changed=int(changed.sum()), n=len(rows)*750, max_logits=float(maximum.max()),
                delta_pp=float(100*(new-old).mean()/750))


def audit(root):
    methods = [f"{m}_{p}{r}" for m, p, r in product(BRANCHES, ("base","c"), range(3))]
    grid = load_grid(root, "p05", methods, keys=list(product(("c10","c11"), [0], range(3))))
    baseline = [m for m in methods if "_base" in m]
    candidate = [m.replace("_base", "_c") for m in baseline]
    summary = comparison(grid, baseline, candidate)
    checks = [comparison(grid, [f"{m}_{q}0" for m in BRANCHES],
                         [f"{m}_{q}{r}" for m in BRANCHES])
              for q in ("base", "c") for r in (1, 2)]
    require(all(x["map_mismatches"] == x["changed"] == x["max_logits"] == 0 for x in checks),
            "non-reproducible p05")
    summary.update(identical_repeats=True, criterion=summary["median_ratio"] >= 1.25
                   and summary["delta_pp"] >= -1, new_configuration=bool(summary["map_mismatches"]
                   or summary["changed"]))
    return summary


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), indent=2, allow_nan=False))

"""python -m modulation.pairs runs/pilot*  (explicit paths, one matched cohort)."""
import json
import math
import sys
from pathlib import Path
import numpy as np

PAIRS = [
    ("bank:matrix", "modulation:b_layer"),
    ("modulation:b_layer", "modulation:b_group"),
    ("modulation:b_const", "modulation:b_group"),
    ("bank:matrix", "modulation:b_pre"),
    ("bank:matrix", "modulation:b_post"),
    ("modulation:b_pre", "modulation:b_post"),
    ("modulation:b_tilelayer", "modulation:b_tilecall"),
]


def summarize(paths, contrasts=PAIRS):
    runs = {}
    cohort = None
    for path in map(Path, paths):
        args = json.loads((path/"args.json").read_text())
        r = json.loads((path/"result.json").read_text())
        key = r["variant"]
        if key in runs or key != args["variant"] or r["step"] != args["steps"]:
            raise ValueError(path)
        docs = r["dev"]["docs"]
        n = np.array([d["tokens"] for d in docs])
        loss = np.array([d["nll_sum"] for d in docs])
        if (sum(n) <= 0 or sum(n) != r["dev"]["tokens"] or
                not math.isclose(loss.sum(), r["dev"]["nll_sum"], rel_tol=1e-6)):
            raise ValueError("bad dev totals")
        fields = "seed steps batch context lr d layers heads hidden dev_docs".split()
        signature = ([args[k] for k in fields], r["files"], r["tokens"],
                     [(d["doc_id"], d["tokens"]) for d in docs])
        if cohort is not None and cohort != signature:
            raise ValueError("unpaired runs")
        cohort = signature
        runs[key] = loss, r["params"]
    for a, b in contrasts:
        if a not in runs or b not in runs:
            continue
        delta = runs[b][0] - runs[a][0]
        rng = np.random.Generator(np.random.PCG64(170717))
        draws = []
        for _ in range(100):
            ids = rng.integers(len(n), size=(100, len(n)))
            total = n[ids].sum(1)
            valid = total > 0
            draws.extend(delta[ids].sum(1)[valid] / total[valid])
        diff = delta.sum()/n.sum()
        yield dict(reference=a, candidate=b, extra_params=runs[b][1]-runs[a][1],
                   dev_delta_nll=diff, dev_delta_ppl_pct=100*math.expm1(diff),
                   ci95_pct=(100*np.expm1(np.quantile(draws, [.025, .975]))).tolist())


if __name__ == "__main__":
    for row in summarize(sys.argv[1:]):
        print(json.dumps(row, allow_nan=False))

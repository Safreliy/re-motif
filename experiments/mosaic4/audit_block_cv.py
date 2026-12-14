"""Recompute paired 5-fold vs 80/20 selection within source (plan 181da69)."""
import argparse
import json
from itertools import product
from pathlib import Path
from statistics import mean

import numpy as np

from audit import ROOT, require
from audit_blocks import verify
from stats import records, describe


def check(row, ref):
    for key in ("task", "method", "mode", "seed", "support", "k", "block", "source", "source_sha",
                "table_sha", "query_sha", "support_sha", "adapt_seed", "plan_sha", "split", "n"):
        require(row[key] == ref[key], key)
    parity = (int(row["task"][1:]) + row["support"] + row["seed"]) % 2
    require(row["first"] == ("single", "five")[parity], "Timing order")
    a, b = row["single"], row["five"]
    require(a["pred"] == ref["pred"] and a["hits"] == ref["correct"], "Replay predictions")
    require(a["winner"] == ref["log"]["winner"] and a["correct"] == ref["log"]["correct"], "Replay scores")
    folds = np.asarray(b["inner_folds"])
    k = row["k"]
    require(folds.shape == (5, 32) and folds.dtype.kind in "iu" and 0 <= folds.min()
            and folds.max() <= k, "Fold counts")
    require(folds[4].tolist() == a["correct"] and folds.sum(axis=0).tolist() == b["correct"], "Held-out part")
    for run, n in ((a, k), (b, 5*k)):
        require(run["winner"] == int(np.argmax(run["correct"])) and run["n"] == n, "Winner")
        p = np.asarray(run["pred"])
        require(p.shape == (1200,) and p.dtype.kind in "iu" and 0 <= p.min() and p.max() < 5, "Classes")
        require(int((p == np.repeat(np.arange(5), 240)).sum()) == run["hits"], "Top-1")
        require(0 < run["fit_s"] < float("inf"), "Timing")
    if a["winner"] == b["winner"]:
        require(a["pred"] == b["pred"], "Changed refit on identical winner")
    return dict(single=a["hits"]/12, five=b["hits"]/12, delta_pp=(b["hits"]-a["hits"])/12,
                single_ms=1000*a["fit_s"], five_ms=1000*b["fit_s"], delta_ms=1000*(b["fit_s"]-a["fit_s"]),
                changed=int(a["winner"] != b["winner"]), first_five=parity)


def aggregate(data, k, plan):
    grid = list(product(range(5), range(3)))
    tasks = sorted(plan["tasks"])

    def summary(names):
        out = {}
        for method in ("fold_grow", "fold_static"):
            cells = [data[t,k,s,r,method] for t in names for s,r in grid]
            d = {key:mean(c[key] for c in cells) for key in cells[0]}
            d["time_ratio"] = d["five_ms"]/d["single_ms"]
            d["n"] = len(cells)
            out[method] = d
        out["growth_contrast_change_pp"] = out["fold_grow"]["delta_pp"]-out["fold_static"]["delta_pp"]
        return out

    total = summary(tasks)
    conditional = {}
    for method in ("fold_grow", "fold_static"):
        require(total[method]["first_five"] == .5, "Counterbalance")
        for field in ("delta_pp", "delta_ms"):
            points = {(s,r):mean(data[t,k,s,r,method][field] for t in tasks) for s,r in grid}
            ci = describe(points)
            require(abs(ci["mean"]-total[method][field]) < 1e-7, "Unequal weighting")
            conditional[method+"_"+field] = [ci["lo"], ci["hi"]]
    return dict(k=k, overall=total, conditional95=conditional, per_task={t:summary([t]) for t in tasks},
                per_block=[dict(block=b["block"], tasks=b["recipients"], **summary(b["recipients"]))
                           for b in plan["blocks"]])


def audit(base, cv):
    mode = verify(base)["mode"]
    refs = {r["checkpoint"]:r for r in records([base]) if r["method"] != "fold_source"}
    require(len(refs) == 600, "Base checkpoints")
    data = {}
    for row in records([cv]):
        key = tuple(row[n] for n in ("task", "k", "seed", "support", "method"))
        require(key not in data, "Repeated run")
        data[key] = check(row, refs.pop(row["reference"]))
    require(not refs, "Missing comparisons")
    plan = json.loads((ROOT/"source_fold.json").read_text())
    return dict(mode=mode, pairs=len(data), baseline_scores=len(data)*32, baseline_predictions=len(data)*1200,
                results=[aggregate(data,k,plan) for k in (100,20)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", nargs=2, type=Path, action="append", required=True, metavar=("BASE","CV"))
    print(json.dumps([audit(*pair) for pair in parser.parse_args().pair], indent=2))

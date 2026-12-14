"""Check table-exchange controls on held-out source tasks (plan 972bade)."""
import argparse
from itertools import product
import json
from pathlib import Path
from statistics import mean

import numpy as np

from audit import ROOT, require
from audit_blocks import verify
from stats import describe, records


CASES = {"fold_grow_random":"GR", "fold_grow_static":"GS", "fold_static_grow":"SG"}
GRID = list(product(range(5), range(3)))


def summarize(points, plan, k):
    names = sorted(plan["tasks"])

    def group(tasks, grid=GRID):
        acc = {case:mean(points[t,k,s,r,case] for t in tasks for s,r in grid)/12
               for case in ("GG", "SS", "GR", "GS", "SG")}
        gg, ss, gr, gs, sg = (acc[name] for name in ("GG", "SS", "GR", "GS", "SG"))
        return dict(accuracy=acc, delta_pp=dict(GG_GR=gg-gr, GG_GS=gg-gs, SG_SS=sg-ss,
            GG_SG=gg-sg, GS_SS=gs-ss, interaction=gg-gs-sg+ss, GG_SS=gg-ss))

    total = group(names)
    by_pair = {pair:group(names, [pair])["delta_pp"] for pair in GRID}
    intervals = {}
    for field, value in total["delta_pp"].items():
        d = describe({pair:v[field] for pair,v in by_pair.items()})
        require(abs(d["mean"]-value) < 1e-8, "Weighting")
        intervals[field] = [d["lo"], d["hi"]]
    return dict(k=k, overall=total, conditional95=intervals, per_task={t:group([t]) for t in names},
                per_block=[dict(block=b["block"], tasks=b["recipients"], **group(b["recipients"]))
                           for b in plan["blocks"]])


def audit(base, cv, controls):
    mode = verify(base)["mode"]
    plan = json.loads((ROOT/"source_fold.json").read_text())
    maps = {row["reference"]:row["maps_sha"] for row in records([cv])}
    original, points, random_tables = {}, {}, {}
    for row in records([base]):
        if row["method"] == "fold_source":
            continue
        cell = tuple(row[n] for n in ("task", "k", "seed", "support"))
        branch = "G" if row["method"] == "fold_grow" else "S"
        original[cell,branch] = row
        points[(*cell,branch*2)] = row["correct"]
    errors = []
    for row in records([controls]):
        case = CASES[row["method"]]
        cell = tuple(row[n] for n in ("task", "k", "seed", "support"))
        t,k,s,r = cell
        ref = original[cell,case[0]]
        weights = original[cell,"G" if case[1] == "R" else case[1]]
        for field in ("mode", "block", "source", "source_sha", "query_sha", "support_sha",
                      "adapt_seed", "plan_sha", "split", "n"):
            require(row[field] == ref[field], field)
        require(row["weights"] == weights["source"] and row["weights_sha"] == weights["source_sha"],
                "Weights origin")
        require(row["maps_sha"] == maps[ref["checkpoint"]], "Different candidates")
        if case[1] == "R":
            h = row["table_sha"]
            require(len(h)==64 and h != weights["table_sha"], "Unchanged table")
            require(random_tables.setdefault((row["block"],s), h) == h, "Random table drift")
            require(row["bias_exact"] is True, "Bias drift")
            errors.append(row["norm_err"])
        else:
            require(row["table_sha"] == weights["table_sha"], "Weights drift")
        log = row["log"]
        scores = np.asarray(log["correct"])
        require(scores.shape == (32,) and log["n"] == k and scores.min() >= 0 and scores.max() <= k and
                int(np.argmax(scores)) == log["winner"], "Winner")
        pred = np.asarray(row["pred"])
        require(pred.shape == (1200,) and pred.dtype.kind in "iu" and 0 <= pred.min() and pred.max() < 5,
                "Predictions")
        hits = int((pred == np.repeat(np.arange(5), 240)).sum())
        require(hits == row["correct"] and (*cell,case) not in points, "Count or duplicate")
        points[(*cell,case)] = hits
    require(len(points)==1500 and len(errors)==300 and len(random_tables)==25, "Incomplete arms")
    require(np.isfinite(errors).all() and min(errors)>=0, "Invalid norm log")
    return dict(mode=mode, controls=len(points)-len(original), random_tables=len(random_tables),
                max_norm_error=max(errors), results=[summarize(points, plan, k) for k in (100,20)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--series", nargs=3, type=Path, action="append", required=True,
                        metavar=("BASE","CV","CONTROLS"))
    print(json.dumps([audit(*group) for group in parser.parse_args().series], indent=2))

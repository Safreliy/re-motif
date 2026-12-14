"""Paired four-view audit on fixed source folds (9df06462)."""
import argparse
from itertools import product
import json
from pathlib import Path
from statistics import mean

import numpy as np

from audit import ROOT, require
from audit_readout import ARMS, SHA, ident, summary
from stats import records

VIEWS = ("base", "shift")
MODES = ("dag", "spatial")
KS = (100, 20)


def price(n, run, flat, views):
    d, c = 192, 5
    fixed = (d-1)*d*(2*d-1)//6 + d*d*c
    fit = n*4//5
    for i, name in enumerate(("structural_mac", "dense_mac")):
        batch, one = run["search_patch"][i], run["winner_patch"][i]
        require((batch == one == 0) if flat else batch >= one > 0, "Patch counts")
        selection = 32*(fit*d*d+n*d*c+fixed) + 64*views*n*batch
        expected = dict(search=0 if flat else selection,
                        refit=n*(d*d+d*c+64*views*one)+fixed,
                        eval=1200*(d*c+64*views*one))
        require(run[name] == expected, "Incorrect "+name)


def check(row, ref, maps, plan):
    mode, arm, task, k, s, r = ident(row)
    flat = mode == "flat"
    require(row["n"] == 1200 and row["plan_sha"] == SHA and row["split"] == "source_fold", "Split")
    require(task in plan["blocks"][row["block"]]["recipients"], "Recipient")
    hashes = plan["tasks"][task]["sha256"]
    require(row["query_sha"] == hashes["query"] and
            row["support_sha"] == hashes["support"][str(k)][str(r)], "Index lists")
    first = "shift" if (int(task[1:])+(s or 0)+r)%2 == 0 else "base"
    require(row["first"] == first and set(row["runs"]) == set(VIEWS), "Order")
    if not flat:
        for field in ("source", "source_sha", "table_sha", "adapt_seed"):
            require(row[field] == ref[field], field)
    base = row["runs"]["base"]
    require(base["pred"] == (ref["pool"]["base"]["pred"] if flat else ref["pred"]), "Base replay")
    result = {}
    for name, run in row["runs"].items():
        require(run["maps_sha"] == maps and run["search_patch"] == base["search_patch"], "Candidates")
        scores = run["correct"]
        if flat:
            require(scores == [] and run["winner"] is None and run["fit_s"] == 0, "Flat selection")
        else:
            require(len(scores) == 32 and 0 <= min(scores) <= max(scores) <= k and
                    run["winner"] == scores.index(max(scores)), "Support selection")
            if name == "base":
                require(all(run[f] == ref["log"][f] for f in ("correct", "winner")), "Base selection")
        times = np.array([run[f] for f in ("fit_s", "refit_s", "eval_s")])
        require(np.isfinite(times).all() and min(times) >= 0, "Timing")
        price(5*k, run, flat, 1 if name == "base" else 4)
        p = np.asarray(run["pred"])
        require(p.shape == (1200,) and p.dtype.kind in "iu" and 0 <= p.min() <= p.max() < 5, "Predictions")
        hits = int((p == np.repeat(np.arange(5), 240)).sum())
        require(hits == run["hits"], "Correct count")
        result[name] = hits/12
    return result


def audit(base, maps, runs):
    plan = json.loads((ROOT/"source_fold.json").read_text())
    expected = set(product(MODES, ARMS[:2], plan["tasks"], KS, range(5), range(3)))
    hashes = {ident(row):row["maps_sha"] for row in records(maps)}
    require(hashes.keys() == expected and all(len(h)==64 for h in hashes.values()), "Reference maps")
    expected.update(product(["flat"], ["flat_patch"], plan["tasks"], KS, [None], range(3)))
    refs = {ident(row):row for row in records(base) if row["method"] != "fold_source"}
    require(refs.keys() == expected, "Reference grid")
    points, costs = {}, {}
    for row in records(runs):
        key = ident(row)
        require(key in expected and key not in points, "Unexpected or repeated key")
        points[key] = check(row, refs[key], hashes.get(key), plan)
        mode, arm, _, k, _, _ = key
        for name, run in row["runs"].items():
            costs.setdefault((mode,arm,k,name), []).append(run)
    require(points.keys() == expected, "Incomplete grid")
    prices = []
    for (mode,arm,k,name), group in sorted(costs.items()):
        times = {f:mean(run[f] for run in group) for f in ("fit_s","refit_s","eval_s")}
        mac = {f:{stage:mean(run[f][stage] for run in group) for stage in ("search","refit","eval")}
               for f in ("structural_mac","dense_mac")}
        prices.append(dict(mode=mode,method=arm,k=k,view=name,count=len(group),**times,**mac))
    return dict(cells=len(points), predictions=len(points)*2400, base_replayed=len(points)*1200,
                groups=[summary(points,plan,m,k,VIEWS) for m,k in product(MODES,KS)], mean_costs=prices)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", nargs=3, type=Path, required=True, help="z40 z41 zb0")
    parser.add_argument("--maps", nargs=2, type=Path, required=True, help="z42 z43")
    parser.add_argument("--runs", nargs=3, type=Path, required=True, help="zf0 zf1 zf2")
    print(json.dumps(audit(**vars(parser.parse_args())), indent=2))

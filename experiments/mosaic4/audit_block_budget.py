"""Verify all nested source-fold budgets and paired contrasts from plan dab0651."""
import argparse
import json
from itertools import product
from pathlib import Path
from statistics import mean

import numpy as np

from audit import ROOT, require
from audit_blocks import verify
from stats import records, describe


BUDGETS = (8, 16, 32, 64, 128)
ARMS = ("fold_grow", "fold_static")
GRID = list(product(range(5), range(3)))


def check(row, ref, cv):
    for name in ("task", "method", "mode", "seed", "support", "k", "block", "source", "source_sha",
                 "table_sha", "query_sha", "support_sha", "adapt_seed", "plan_sha", "split", "n"):
        require(row[name] == ref[name], name)
    require(row["maps_sha"] == cv["maps_sha"], "32 maps")
    scores = np.asarray(row["correct"])
    require(scores.shape == (128,) and scores.dtype.kind in "iu" and 0 <= scores.min()
            and scores.max() <= row["k"], "Inner score array")
    require(scores[:32].tolist() == ref["log"]["correct"], "Reference scores")
    prefixes = row["prefixes"]
    require(set(prefixes) == set(map(str, BUDGETS)), "Missing prefix")
    base = prefixes["32"]
    require(base["winner"] == ref["log"]["winner"] and base["pred"] == ref["pred"], "32-map replay")
    signatures, costs = row["map_sha"], row["mac_per_image"]
    require(len(signatures) == len(costs) == 128 and all(len(s) == 64 for s in signatures), "Map IDs")
    require(all(m > 0 and m % 64 == 0 for m in costs), "Per-image MAC")
    k = row["k"]
    fixed = 192 * 191 * 383 // 6 + 5 * 192**2
    search_head = 4*k*192**2 + 5*k*192*5 + fixed
    refit_head = 5*k*(192**2 + 192*5) + fixed
    selected = {}
    out = {}
    elapsed = mac = 0
    for budget in BUDGETS:
        entry = prefixes[str(budget)]
        winner = int(np.argmax(scores[:budget]))
        require(winner == entry["winner"], "Incorrect prefix argmax")
        pred = np.asarray(entry["pred"])
        require(pred.shape == (1200,) and pred.dtype.kind in "iu" and 0 <= pred.min() and pred.max() < 5,
                "Predictions")
        hits = int((pred == np.repeat(np.arange(5), 240)).sum())
        require(hits == entry["hits"], "Top-1")
        require(selected.setdefault(winner, entry["pred"]) == entry["pred"], "Repeat winner")
        require(elapsed < entry["fit_s"] and mac < entry["search_mac"], "Cumulative cost")
        elapsed, mac = entry["fit_s"], entry["search_mac"]
        require(mac == 5*k*sum(costs[:budget]) + budget*search_head, "Prefix MAC")
        require(entry["refit_mac"] == 5*k*costs[winner] + refit_head, "Refit MAC")
        unique = len(set(signatures[:budget]))
        require(entry["unique"] == unique, "Unique count")
        out[budget] = dict(unique=unique, accuracy=hits/12, inner=100*int(scores[winner])/row["k"],
                           changed=int(winner != base["winner"]), fit_ms=elapsed*1000,
                           refit_ms=entry["refit_s"]*1000, mac=mac + entry["refit_mac"])
    return out


def aggregate(data, k, plan):
    names = sorted(plan["tasks"])

    def summary(tasks, grid=GRID):
        table = {}
        for budget in BUDGETS:
            item = {}
            for arm in ARMS:
                cells = [data[t,k,s,r,arm][budget] for t in tasks for s,r in grid]
                item[arm] = {key:mean(c[key] for c in cells) for key in cells[0]}
            item["growth_pp"] = item["fold_grow"]["accuracy"] - item["fold_static"]["accuracy"]
            table[budget] = item
        delta = {m:table[128][m]["accuracy"]-table[32][m]["accuracy"] for m in ARMS}
        delta["interaction"] = delta["fold_grow"] - delta["fold_static"]
        return dict(prefixes=table, change_128_minus_32_pp=delta)

    total = summary(names)
    paired = {pair:summary(names, [pair])["change_128_minus_32_pp"] for pair in GRID}
    ci = {}
    for field, value in total["change_128_minus_32_pp"].items():
        result = describe({pair:d[field] for pair,d in paired.items()})
        require(abs(result["mean"]-value) < 1e-8, "Pair weights")
        ci[field] = [result["lo"], result["hi"]]
    return dict(k=k, overall=total, conditional95=ci, per_task={t:summary([t]) for t in names},
                per_block=[dict(block=b["block"], tasks=b["recipients"], **summary(b["recipients"]))
                           for b in plan["blocks"]])


def audit(base, cv, budget):
    mode = verify(base)["mode"]
    refs = {r["checkpoint"]:r for r in records([base]) if r["method"] != "fold_source"}
    hashes = {r["reference"]:r for r in records([cv])}
    require(len(refs) == 600 and hashes.keys() == refs.keys(), "Inconsistent base coverage")
    data = {}
    map_sets = {}
    for row in records([budget]):
        key = tuple(row[n] for n in ("task", "k", "seed", "support", "method"))
        require(key not in data, "Repeated run")
        data[key] = check(row, refs.pop(row["reference"]), hashes[row["reference"]])
        common = key[:1] + key[2:]
        maps = row["map_sha"], row["mac_per_image"]
        require(map_sets.setdefault(common, maps) == maps, "Candidate stream changed with K")
    require(not refs, "Incomplete grid")
    plan = json.loads((ROOT/"source_fold.json").read_text())
    return dict(mode=mode, cells=len(data), predictions=len(data)*len(BUDGETS)*1200,
                results=[aggregate(data,k,plan) for k in (100,20)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--series", nargs=3, type=Path, action="append", required=True,
                        metavar=("BASE","CV","BUDGET"))
    print(json.dumps([audit(*group) for group in parser.parse_args().series], indent=2))

"""Audit paired wall-clock search on held-out source categories (5c124cc)."""
import argparse
from itertools import product
import json
from math import isfinite
from pathlib import Path
from statistics import mean, median

import numpy as np

from audit import require, ROOT
from stats import records, describe


def key(row):
    return tuple(row[f] for f in ("mode","k","task","seed","support","method"))


def check(row, ref, limit):
    mode,k,t,s,r,m = key(row)
    for field in ("source_sha","table_sha","query_sha","support_sha","plan_sha","adapt_seed","block"):
        require(row[field] == ref[field],field)
    calibration = limit is None
    runs = row["repeats"]
    require(len(runs) == (1 if calibration else 5), "Count of repeats")
    for index,d in enumerate(runs):
        grow_first = (int(t[1:])+s+r+index)%2 == 0
        require(d["repeat"] == index and d["first"] == (grow_first == (m=="fold_grow")), "Order")
        times = d["pack_s"]
        require(1 <= len(times) <= 8 and all(isfinite(b) and a < b for a,b in zip([0]+times,times)),
                "Packet timing")
        require(d["fit_s"] == times[-1], "Search timer")
        require(d["limit_s"] == limit, "Wrong common limit")
        if calibration:
            require(len(times) == 4, "Calibration")
            count = 32
        else:
            count = 8*sum(v <= limit for v in times)
            require(all(v <= limit for v in times[:-1]) and (len(times)==8 or times[-1]>limit), "Early/late stop")
            require(abs(d["overrun_s"]-max(0,times[-1]-limit)) < 1e-8, "Deadline excess")
        require(d["accepted"] == count, "Admitted maps")
        scores = d["correct"]
        require(len(scores) == 8*len(times) and 0 <= min(scores) <= max(scores) <= k, "Scores")
        n = min(len(scores),32)
        require(scores[:n] == ref["log"]["correct"][:n], "Baseline inner scores")
        winner = scores.index(max(scores[:count])) if count else None
        require(winner == d["winner"], "Winner")
        if calibration:
            continue
        if not count:
            require(d["hits"] == 0 and d["pred"] == [] and d["refit_s"] == 0, "Failure handling")
            continue
        pred = np.asarray(d["pred"])
        require(pred.shape==(1200,) and pred.dtype.kind in "iu" and 0 <= pred.min() and pred.max()<5, "Pred")
        require(d["hits"] == int((pred==np.repeat(np.arange(5),240)).sum()), "Top-1")
        if winner == ref["log"]["winner"]:
            require(d["pred"] == ref["pred"], "Changed baseline winner prediction")
    return runs


def pair_summary(grow, static):
    both = [(a,b) for a,b in zip(grow,static,strict=True) if a["accepted"] and b["accepted"]]
    item = dict(success_both=len(both)/5, paired_repeats=len(both))
    for name,runs,j in (("grow",grow,0),("static",static,1)):
        item[name+"_success"] = mean(int(x["accepted"]>0) for x in runs)
        item[name+"_all"] = mean(x["hits"] for x in runs)/12
        item[name+"_paired"] = mean(v[j]["hits"] for v in both)/12 if both else None
        item[name+"_maps"] = mean(x["accepted"] for x in runs)
        for field in ("fit_s","refit_s","overrun_s"):
            item[name+"_"+field[:-1]+"ms"] = 1000*mean(x[field] for x in runs)
    item["paired_delta_pp"] = item["grow_paired"]-item["static_paired"] if both else None
    item["all_delta_pp"] = item["grow_all"]-item["static_all"]
    return item


def average(points):
    out = {}
    for field in points[0]:
        values = [p[field] for p in points if p[field] is not None]
        out[field] = mean(values) if values else None
    return out


def audit(reference, calibration, searches):
    refs = {key(r):r for r in records(reference) if r["method"]!="fold_source"}
    plan = json.loads((ROOT/"source_fold.json").read_text())
    modes = ("dag","spatial")
    ks = (100,20)
    arms = ("fold_grow","fold_static")
    require(refs.keys() == set(product(modes,ks,plan["tasks"],range(5),range(3),arms)), "Reference")
    timings = {}
    for row in records([calibration]):
        cid = key(row)
        require(cid not in timings, "Repeated calibration")
        timings[cid] = check(row,refs[cid],None)[0]["pack_s"][-1]
    require(timings.keys()==refs.keys(), "Calibration grid")
    result = []
    measured = {}
    if searches:
        for row in records(searches):
            cid = key(row)
            require(cid not in measured, "Duplicate measurement")
            measured[cid] = row
        require(measured.keys()==refs.keys(), "Measurement grid")
    for mode,k in product(modes,ks):
        meds = {arm:median(v for cid,v in timings.items() if cid[:2]==(mode,k) and cid[-1]==arm) for arm in arms}
        limit = min(meds.values())
        item = dict(mode=mode, k=k, median_s=meds, limit_s=limit)
        result.append(item)
        if not searches:
            continue
        tasks = {}
        pairs = {}
        missing = total = 0
        for t in plan["tasks"]:
            cells = []
            for s,r in product(range(5),range(3)):
                ids = [(mode,k,t,s,r,m) for m in arms]
                value = pair_summary(*(check(measured[i],refs[i],limit) for i in ids))
                total += value["paired_repeats"]
                missing += int(value["paired_repeats"]==0)
                pairs[t,s,r] = value
                cells.append(value)
            tasks[t] = average(cells)
        blocks = [average([tasks[t] for t in b["recipients"]]) for b in plan["blocks"]]
        summary = average(blocks)
        intervals = {}
        for field in ("paired_delta_pp","all_delta_pp"):
            if missing and field=="paired_delta_pp":
                continue
            d = describe({(s,r):mean(pairs[t,s,r][field] for t in tasks)
                          for s,r in product(range(5),range(3))})
            require(abs(d["mean"]-summary[field])<1e-8, "Cell weighting")
            intervals[field] = [d["lo"],d["hi"]]
        counts = {}
        for arm in arms:
            admitted = [run["accepted"] for cid,row in measured.items()
                        if cid[:2]==(mode,k) and cid[-1]==arm for run in row["repeats"]]
            require(len(admitted)==750,"Repetitions per arm")
            counts[arm] = {n:admitted.count(n) for n in range(0,65,8)}
        item.update(paired_repeats=total,missing_cells=missing,overall=summary,per_task=tasks,
                    per_block=blocks,conditional95=intervals,accepted_counts=counts)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",nargs=2,type=Path,required=True)
    p.add_argument("--calibration",type=Path,required=True)
    p.add_argument("--search",nargs=2,type=Path)
    a=p.parse_args()
    print(json.dumps(audit(a.base,a.calibration,a.search),indent=2,allow_nan=False))

"""Audit source-only transfer against leave-two-out plan 8869ce6."""
import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from statistics import mean
import numpy as np

from audit import ROOT,require
from audit_source import check_round
from stats import records,describe
from data import adapt_seed


SHA = "10a8b0a4b9b903611171f795f8f57410747a434e5735b7f7c3e0118a6790398c"


def fold_summary(points,k,blocks):
    tasks = sorted({t for t,b,s,r,g in points if b==k})
    grid = list(product(range(5),range(3)))
    def cell(t,s,r):
        a,b = (points[t,k,s,r,g] for g in (True,False))
        return (a-b)/12
    def aggregate(names):
        grow,static = [mean(points[t,k,s,r,g] for t in names for s,r in grid)/12 for g in (True,False)]
        return dict(grow=grow,static=static,delta_pp=grow-static)
    task_data = {t:aggregate([t]) for t in tasks}
    block_data = [dict(block=b["block"],tasks=b["recipients"],**aggregate(b["recipients"])) for b in blocks]
    deltas = [b["delta_pp"] for b in block_data]
    # Reuse identical sampled axes across the five overlapping donor sets.
    by_seed_support = {(s,r):mean(cell(t,s,r) for t in tasks) for s,r in grid}
    ci = describe(by_seed_support)
    require(abs(ci["mean"]-mean(deltas))<1e-8,"Block weighting")
    return dict(k=k,per_task=task_data,per_block=block_data,overall=aggregate(tasks),
        positive_blocks=sum(d>0 for d in deltas),block_range=[min(deltas),max(deltas)],
        seed_delta_pp=[mean(by_seed_support[s,r] for r in range(3)) for s in range(5)],
        support_delta_pp=[mean(by_seed_support[s,r] for s in range(5)) for r in range(3)],
        conditional_lo=ci["lo"],conditional_hi=ci["hi"])


def support_interaction(points, plan):
    """Requested after z40. Compare matched K=20 and 100, not independent runs."""
    cells = {}
    for t,task in plan["tasks"].items():
        for s,r in product(range(5),range(3)):
            rows = task["support"]
            require(rows["20"][str(r)] == [v[:20] for v in rows["100"][str(r)]], "Non-nested support")
            low,high = [points[t,k,s,r,True]-points[t,k,s,r,False] for k in (20,100)]
            cells[t,s,r] = (low-high)/12
    tasks = {t:mean(cells[t,s,r] for s,r in product(range(5),range(3))) for t in plan["tasks"]}
    blocks = [mean(tasks[t] for t in b["recipients"]) for b in plan["blocks"]]
    ci = describe({(s,r):mean(cells[t,s,r] for t in tasks) for s,r in product(range(5),range(3))})
    require(abs(mean(blocks)-ci["mean"])<1e-8, "Interaction weights")
    return dict(after_z40=True, nested=True, delta_pp=ci["mean"], conditional_lo=ci["lo"],
                conditional_hi=ci["hi"], per_task=tasks, per_block=blocks)


def verify(folder, steps=300):
    raw = (ROOT/"source_fold.json").read_bytes().replace(b"\r\n",b"\n")
    require(sha256(raw).hexdigest()==SHA,"Fold plan changed")
    plan = json.loads(raw)
    rows = list(records([folder]))
    fits = {}
    points = {}
    modes = set()
    for row in rows:
        require(row["plan_sha"]==SHA,"Stale fold")
        if row["method"]!="fold_source":
            continue
        block,seed = row["block"],row["seed"]
        b = plan["blocks"][block]
        config = row["config"]
        mode,grow = config["mode"],config["grow"]
        modes.add(mode)
        require(config==dict(mode=mode,grow=grow,steps=steps,batch=64,population=16,pack=8),"Source settings")
        donors = b["donors"]
        require(row["donors"]==donors and row["recipients"]==b["recipients"],"Source leakage")
        require(row["data_sha"]=={t:{part:plan["tasks"][t]["sha256"][part] for part in ("fit","hold")}
                                  for t in donors},"Donor indices")
        require([g["generation"] for g in row["log"]]==[1,2],"Wrong number of rounds")
        parents=set()
        for g in row["log"]:
            check_round(g,grow,parents,16,mode,tasks=8)
            if grow:
                for p in g["proposals"]:
                    require(p["donor"]==donors[p["source_task"]],"Donor remapping")
        require((block,seed,grow) not in fits,"Duplicate library")
        fits[block,seed,grow] = row
    require(set(fits)==set(product(range(5),range(5),(True,False))) and len(modes)==1,"Incomplete sources")
    require(len({row["table_sha"] for row in fits.values()})==50,"Shared weights across folds")
    mode = modes.pop()
    for row in rows:
        if row["method"]=="fold_source":
            continue
        require(row["method"] in ("fold_grow","fold_static") and row["mode"]==mode and
                row["split"]=="source_fold","Wrong family")
        t,k,s,r,b = (row[n] for n in ("task","k","seed","support","block"))
        g = row["method"]=="fold_grow"
        src = fits[b,s,g]
        require(t in src["recipients"] and t not in src["donors"],"Fold recipient")
        for field,target in [("table_sha","table_sha"),("source","checkpoint"),("source_sha","sha256")]:
            require(row[field]==src[target],"Changed library")
        hashes = plan["tasks"][t]["sha256"]
        require(row["query_sha"]==hashes["query"] and row["support_sha"]==hashes["support"][str(k)][str(r)],
                "Query / support mismatch")
        log = row["log"]
        require(row["adapt_seed"]==adapt_seed(t,s,r) and len(log["correct"])==32
                and log["n"]==k and log["winner"]==int(np.argmax(log["correct"])),"Selection")
        pred = np.asarray(row["pred"])
        require(pred.shape==(1200,) and row["n"]==1200 and pred.min()>=0 and pred.max()<5,"Output")
        n = int((pred==np.repeat(np.arange(5),240)).sum())
        require(n==row["correct"] and (t,k,s,r,g) not in points,"Count or repeated adaptation")
        points[t,k,s,r,g]=n
    require(set(points)==set(product(plan["tasks"],[100,20],range(5),range(3),[True,False])),"Incomplete")
    return dict(mode=mode,libraries=len(fits),adaptations=len(points),predictions=len(points)*1200,
                source_s=sum(row["seconds"] for row in fits.values()),
                growth_k20_minus_k100=support_interaction(points,plan),
                results=[fold_summary(points,k,plan["blocks"]) for k in [100,20]])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs",nargs="+",type=Path)
    print(json.dumps([verify(path) for path in p.parse_args().inputs],indent=2))

"""Recompute source rankings, quotas, held-out deltas, genealogy and placement counts."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
from statistics import mean
import argparse
import json

from audit import require
from stats import records


def held(scores, tasks=10):
    require(len(scores)==tasks, "Missing source task")
    hits = [round(x*250) for x in scores]
    require(all(0<=n<=250 and abs(n/250-x)<1e-6 for x,n in zip(scores,hits)), "Hold denominator")
    return sum(hits)/(250*tasks)


def check_round(g, grow, parents, population, mode, tasks=10):
    gen = g["generation"]
    proposals = g["proposals"]
    require([p["index"] for p in proposals]==list(range(population)), "Index or population")
    require(len(g["baseline"])==tasks,"Source grid")
    donors = sorted(range(tasks),key=lambda i:-g["baseline"][i][i])[:tasks//2]
    for scores in g["baseline"]:
        held(scores,tasks)
    distinct = set()
    winners = []
    scores = []
    for p in proposals:
        acc,original = held(p["acc"],tasks),held(p["original"],tasks)
        quality = acc - p["bits_proxy"]*1e-6 - p["mac_patch"]*1e-5
        delta = quality - original + p["initial_bits"]*1e-6 + p["initial_mac"]*1e-5
        for field,expect in [("score",quality),("delta",acc-original),("delta_penalized",delta)]:
            require(abs(expect-p[field])<1e-7, f"Bad {field}")
        scores.append(round(quality,6))
        if grow:
            require(p["source_task"] in donors, "Unranked donor")
            parent_ids = [k for k,_ in p["type"]["nodes"]]
            require(p["type"]["gen"]==gen and all(0<=k<64 or k in parents for k in parent_ids), "DAG")
            require(gen==1 or any(k in parents for k in parent_ids), "No older macro")
            placements = {"free":(6,3),"spatial":(12,6),"mesh":(8,4)}
            require(p["placements"]>=1, "Missing source calls")
            if mode in placements:
                require(p["placements"]==placements[mode][gen-1], "Unexpected source calls")
    for i in sorted(range(len(scores)),key=lambda i:-scores[i]):
        p = proposals[i]
        signature = json.dumps(p.get("type",i),sort_keys=True)
        if signature not in distinct:
            distinct.add(signature)
            if len(winners)<4:
                winners.append(p)
    require(len(distinct)==g["distinct"], "Distinct count")
    require(len(winners)==g["survivors"]==sum(p["accepted"] for p in proposals)
            and all(p["accepted"] for p in winners), "Winner set")
    calls = Counter()
    if grow:
        require(len(g["training_usage"])==len(winners), "Missing usage")
        for p,usage in zip(sorted(winners,key=lambda p:p["id"]),g["training_usage"]):
            require(p["id"]==64+len(parents), "ID order")
            parents.add(p["id"])
            require(len(usage)==tasks and sum(n>0 for n in usage)>=2, "No transfer across source tasks")
            require(set(usage)<={0,p["placements"]}, "Inconsistent placements")
            calls[p["id"]] = sum(usage)
    accepted = [p for p in proposals if p["accepted"]]
    pos = sum(p["delta_penalized"]>0 for p in proposals)
    require(g["positive_penalized"]==pos, "Positive count")
    return dict(generation=gen,distinct=len(distinct),accepted=len(accepted),rejected=len(proposals)-len(accepted),
                positive_penalized=pos,accepted_positive=sum(p["delta_penalized"]>0 for p in accepted),
                delta_pp=mean(held(p["acc"],tasks)-held(p["original"],tasks) for p in accepted)*100,
                all_delta_pp=mean(held(p["acc"],tasks)-held(p["original"],tasks) for p in proposals)*100,
                winners=[p["index"] for p in winners],calls=calls,operations=Counter(p["op"] for p in accepted))


def summarize_source(rows, root, steps=300, population=16):
    fits = {}
    for row in rows:
        config = row["config"]
        seed,grow = row["seed"],config["grow"]
        require((seed,grow) not in fits, "Duplicate source fit")
        require(config["steps"]==steps and config["population"]==population and config["batch"]==64, "Budget")
        require([g["generation"] for g in row["log"]]==[1,2], "Generations")
        if root:
            require(sha256((root/row["checkpoint"]).read_bytes()).hexdigest()==row["sha256"], "Source checkpoint")
        parents = set()
        fits[seed,grow] = dict(seed=seed,grow=grow,seconds=row["seconds"],sha256=row["sha256"],
                               rounds=[check_round(g,grow,parents,population,config.get("mode","free")) for g in row["log"]])
    require(set(fits)=={(s,b) for s in range(5) for b in [False,True]}, "Pairing")
    report = dict(fits=[fits[k] for k in sorted(fits)],totals=[])
    for grow in (False,True):
        group = [v for v in fits.values() if v["grow"]==grow]
        rounds = [g for fit in group for g in fit["rounds"]]
        report["totals"].append(dict(grow=grow,seconds=sum(f["seconds"] for f in group),
            proposed=sum(g["accepted"]+g["rejected"] for g in rounds),
            accepted=sum(g["accepted"] for g in rounds),positive_penalized=sum(g["positive_penalized"] for g in rounds),
            accepted_positive=sum(g["accepted_positive"] for g in rounds),
            delta_pp=mean(g["delta_pp"] for g in rounds),all_delta_pp=mean(g["all_delta_pp"] for g in rounds)))
    return report


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("--checkpoint-root",type=Path)
    parser.add_argument("--steps",type=int,default=300)
    parser.add_argument("--population",type=int,default=16)
    a = parser.parse_args()
    print(json.dumps(summarize_source(records([a.source]),a.checkpoint_root,a.steps,a.population),indent=2))

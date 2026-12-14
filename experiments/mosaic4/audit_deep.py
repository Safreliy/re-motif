"""Secondary comparison of two and four selection rounds (d29cb73, ee9415a)."""
from argparse import ArgumentParser
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from statistics import mean

import numpy as np

from audit import ROOT, require
from audit_blocks import SHA
from audit_source import held
from data import adapt_seed
from stats import describe, records


def check_fit(row, plan):
    b,s,n = row["block"],row["seed"],row["rounds"]
    cfg = row["config"]
    grow = cfg["grow"]
    block = plan["blocks"][b]
    require(cfg == dict(mode="dag",grow=grow,steps=300,batch=64,population=32//n,pack=8,rounds=n),
            "Training config")
    require(row["donors"] == block["donors"] and row["recipients"] == block["recipients"], "Donor set")
    require(row["data_sha"] == {t:{k:plan["tasks"][t]["sha256"][k] for k in ("fit","hold")}
                                for t in block["donors"]}, "Training rows")
    expected = [60,240] if n == 2 else [60,120,180,240]
    require([g["step"] for g in row["log"]] == expected, "Schedule")
    ids = {i:0 for i in range(64)}
    proposals = 0
    for gen,g in enumerate(row["log"],1):
        require(gen==g["generation"] and len(g["proposals"])==32//n, "Population")
        donors = sorted(range(8),key=lambda i:-g["baseline"][i][i])[:4]
        ranked = []
        for j,p in enumerate(g["proposals"]):
            require(p["index"] == j and p["scaffold_seed"] == s*100000+700+proposals, "Common graph start")
            proposals += 1
            score = held(p["acc"],8) - 1e-6*p["bits_proxy"] - 1e-5*p["mac_patch"]
            require(abs(score-p["score"]) < 1e-7, "Ranking score")
            if grow:
                donor = p["source_task"]
                require(donor in donors and p["donor"] == block["donors"][donor], "Donor identity")
                typ = p["type"]
                require(typ["gen"]==gen and all(i in ids for i,_ in typ["nodes"]), "Parent cycle")
                require(ids[typ["nodes"][0][0]] == gen-1 and p["placements"]>0, "Nested candidate")
            ranked.append((p["score"],j))
        seen = set()
        winners = []
        for _,j in sorted(ranked,key=lambda a:-a[0]):
            p = g["proposals"][j]
            sig = json.dumps(p.get("type",j),sort_keys=True)
            if sig not in seen and len(winners)<8//n:
                winners.append(j)
                if grow:
                    require(p["id"]==len(ids), "New ID")
                    ids[p["id"]] = gen
            seen.add(sig)
        require(len(seen)==g["distinct"] and len(winners)==g["survivors"]==8//n, "Quota")
        require(set(winners)=={p["index"] for p in g["proposals"] if p["accepted"]}, "Winners")
    require(proposals==32 and len(ids)==(72 if grow else 64), "Total budget")
    return b,s,n,grow


def summarize(points, plan, k):
    tasks = sorted(plan["tasks"])
    grid = list(product(range(5),range(3)))

    def summary(names,cells=grid):
        def value(n,g):
            return mean(points[t,k,s,r,n,g] for t in names for s,r in cells)/12
        g2,s2,g4,s4 = (value(n,g) for n,g in product((2,4),(True,False)))
        return dict(accuracy=dict(G2=g2,S2=s2,G4=g4,S4=s4),
                    delta_pp=dict(G2_S2=g2-s2,G4_S4=g4-s4,G4_G2=g4-g2,S4_S2=s4-s2,
                                  interaction=(g4-s4)-(g2-s2)))

    total = summary(tasks)
    by_pair = {p:summary(tasks,[p])["delta_pp"] for p in grid}
    ci = {}
    for field, estimate in total["delta_pp"].items():
        d = describe({p:v[field] for p,v in by_pair.items()})
        require(abs(d["mean"]-estimate)<1e-8, "Weighting")
        ci[field] = [d["lo"],d["hi"]]
    return dict(k=k,overall=total,conditional95=ci,per_task={t:summary([t]) for t in tasks},
                per_block=[dict(block=b["block"],tasks=b["recipients"],**summary(b["recipients"]))
                           for b in plan["blocks"]])


def audit(path):
    raw = (ROOT/"source_fold.json").read_bytes().replace(b"\r\n",b"\n")
    require(sha256(raw).hexdigest()==SHA, "Plan")
    plan = json.loads(raw)
    rows = list(records([path]))
    fits,points,preds = {},{},{}
    for row in rows:
        require(row["mode"]=="dag" and row["plan_sha"]==SHA, "Source plan")
        if row["method"]=="deep_source":
            ident = check_fit(row,plan)
            require(ident not in fits, "Repeated fit")
            fits[ident] = row
    require(fits.keys()==set(product(range(5),range(5),(2,4),(True,False))), "100 fits")
    for row in rows:
        if row["method"]=="deep_source":
            continue
        require(row["method"] in ("deep_grow","deep_static") and row["split"]=="source_fold","Split")
        t,k,s,r,b,n = (row[name] for name in ("task","k","seed","support","block","rounds"))
        g = row["method"] == "deep_grow"
        src = fits[b,s,n,g]
        require(t in src["recipients"] and row["source"] == src["checkpoint"] and
                row["source_sha"] == src["sha256"] and row["table_sha"] == src["table_sha"], "Source")
        hashes = plan["tasks"][t]["sha256"]
        require(row["query_sha"] == hashes["query"] and row["support_sha"] == hashes["support"][str(k)][str(r)]
                and row["adapt_seed"] == adapt_seed(t,s,r), "Indices")
        log = row["log"]
        require(log["calls"]<=48 and log["mac_patch"]<=1024 and log["depth"]<=12, "Budget")
        require(log["n"]==k and len(log["correct"])==32 and log["winner"]==int(np.argmax(log["correct"])),
                "Selection")
        p = np.asarray(row["pred"])
        require(p.shape==(1200,) and p.dtype.kind in "iu" and 0<=p.min() and p.max()<5,"Classes")
        hits = int((p==np.repeat(np.arange(5),240)).sum())
        ident = t,k,s,r,n,g
        require(hits==row["correct"] and ident not in points,"Accuracy or duplicate")
        points[ident] = hits
        preds[ident] = bytes(row["pred"])
    grid = list(product(plan["tasks"],(100,20),range(5),range(3)))
    require(points.keys()=={(*cell,n,g) for cell in grid for n,g in product((2,4),(True,False))},"1200 transfers")
    return dict(fits=len(fits),transfers=len(points),predictions=len(points)*1200,
                static_equal_tables=sum(fits[b,s,2,False]["table_sha"]==fits[b,s,4,False]["table_sha"]
                                        for b,s in product(range(5),range(5))),
                static_equal_predictions=sum(preds[(*cell,2,False)]==preds[(*cell,4,False)] for cell in grid),
                results=[summarize(points,plan,k) for k in (100,20)])


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("path",type=Path)
    print(json.dumps(audit(parser.parse_args().path),indent=2))

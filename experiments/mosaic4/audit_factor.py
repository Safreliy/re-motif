"""Independent z30 audit. Check original lists, replayed scores and factorial contrasts."""
from collections import defaultdict
from itertools import product
from pathlib import Path
import argparse
import json
import random
from statistics import mean
from audit import ROOT,require,manifest
from data import adapt_seed
from stats import check,records,describe


def verify(source,baseline,rows):
    plan=manifest(ROOT/"manifest.json")
    trained={(r["config"]["mode"],r["seed"],r["config"]["grow"]):r for r in source}
    previous={(r["mode"],r["seed"],r["support"],r["task"],r["method"]):r for r in baseline}
    tests={}
    proofs={}
    drift=0
    tables={"static_static":"static_sha","grow_static":"static_sha",
            "static_grow":"grown_sha","grow_grow":"grown_sha",
            "top4":"pre_sha","random4":"pre_sha"}
    for row in rows:
        mode,s,r,t,case=(row[k] for k in ("mode","seed","support","task","case"))
        ident=mode,s,r,t,case
        require(ident not in tests and row["k"]==100 and row["method"]=="factor_"+case,"Unexpected case")
        log=row["log"]
        require(log["adapt_seed"]==adapt_seed(t,s,r) and len(log["correct"])==32,"Paired search")
        info=log["source"]
        require(proofs.setdefault((mode,s),info)==info and log["table_sha"]==info[tables[case]],"Changed table")
        require(info["source_sha"]==[trained[mode,s,g]["sha256"] for g in (False,True)],"Library SHA")
        props=trained[mode,s,True]["log"][1]["proposals"]
        top=[a["index"] for a in sorted((a for a in props if a["accepted"]),key=lambda p:p["id"])]
        rnd=random.Random(474100+s).sample(range(16),4)
        require(info["top"]==info["replay_top"]==top and info["random"]==rnd,"Quartets")
        require(info["intersection"]==sorted(set(top)&set(rnd)),"Overlap")
        require(not info["different"] and info["replay_score_error"]<=1e-7,"Selection drift")
        require(len(info["replay_score"])==16 and
                all(abs(p["score"]-v)<=1e-7 for p,v in zip(props,info["replay_score"])),"Scores")
        check(row,plan,"validation",None)
        if case in ("static_static","grow_grow"):
            old=previous[mode,s,r,t,"free_"+case.split("_")[0]]
            require(row["log"]["correct"]==old["log"]["correct"],"Baseline search drift")
            drift+=sum(a!=b for a,b in zip(row["pred"],old["pred"],strict=True))
        tests[ident]=row["correct"]
    require(set(tests)==set(product(("spatial","dag"),range(5),range(3),("c10","c11"),tables)),"Incomplete grid")
    summary={}
    for mode in ("spatial","dag"):
        deltas=defaultdict(dict)
        for t,s,r in product(("c10","c11"),range(5),range(3)):
            ss,gs,sg,gg,top,rnd=(tests[mode,s,r,t,k] for k in tables)
            for k,x in dict(selection=top-rnd,interaction=gg-sg-gs+ss,
                            definition=((gg-sg)+(gs-ss))/2,weights=((gg-gs)+(sg-ss))/2).items():
                deltas[k][t,s,r]=x/12.5
        summary[mode]={k:dict(**describe(d),tasks={t:mean(v for (task,_,_),v in d.items() if task==t)
                                                   for t in ("c10","c11")}) for k,d in deltas.items()}
    return dict(records=len(tests),predictions=1250*len(tests),baseline_different=drift,
                repeated_tables=sum(v["replay_final_sha"]==v["grown_sha"] for v in proofs.values()),
                max_error=max(v["final_max_error"] for v in proofs.values()),groups=summary)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw",default=ROOT/"raw",type=Path)
    p.add_argument("--jsonl",action="store_true")
    a=p.parse_args()
    def runs(*tags):
        return records([a.raw/(t+(".jsonl" if a.jsonl else "")) for t in tags])
    print(json.dumps(verify(runs("f01","h01"),runs("f02","h02"),runs("z30")),indent=2))

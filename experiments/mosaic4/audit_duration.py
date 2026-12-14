"""Paired source-duration analysis. L=100 replicates are for replay only."""
import argparse
import json
from itertools import product
from pathlib import Path
from statistics import mean

from audit import ROOT, require
from audit_blocks import verify
from stats import records, describe


LENGTHS = (20,100,500)
GRID = list(product(range(5),range(3)))


def summarize(hits,plan,k):
    names = sorted(plan["tasks"])

    def group(tasks,grid=GRID):
        table = {}
        for length in LENGTHS:
            grow,static = [mean(hits[length,t,k,s,r,g] for t in tasks for s,r in grid)/12 for g in (True,False)]
            table[length] = dict(grow=grow,static=static,growth_pp=grow-static)
        contrasts = {}
        for length in (500,20):
            for field in ("grow","static","growth_pp"):
                contrasts[f"{field}_{length}_minus_100"] = table[length][field]-table[100][field]
        return dict(accuracy=table,change_pp=contrasts)

    total = group(names)
    cell = {pair:group(names,[pair])["change_pp"] for pair in GRID}
    ci = {}
    for field, value in total["change_pp"].items():
        d = describe({pair:result[field] for pair,result in cell.items()})
        require(abs(d["mean"]-value)<1e-8, "Pair weights")
        ci[field] = [d["lo"],d["hi"]]
    return dict(k=k,overall=total,conditional95=ci,per_task={t:group([t]) for t in names},
                per_block=[dict(block=b["block"], tasks=b["recipients"], **group(b["recipients"]))
                           for b in plan["blocks"]])


def audit(base, replay, short, long):
    plan = json.loads((ROOT/"source_fold.json").read_text())
    mode = verify(base)["mode"]
    hits, originals, fits, streams, tables, libraries = {}, {}, {}, {}, {}, {}
    pt_matches = 0
    for path,length in ((base,100),(replay,100),(short,20),(long,500)):
        if path!=base:
            require(verify(path,3*length)["mode"]==mode,"Mode")
        for row in records([path]):
            s = row["seed"]
            if row["method"]=="fold_source":
                b, grow = row["block"], row["config"]["grow"]
                if path==base:
                    fits[b,s,grow] = row
                    continue
                require(row["lr"]==.005 and row["model_time_s"]==row["seconds"],"Training schedule")
                if path==replay:
                    old = fits[b,s,grow]
                    pt_matches += int(row["sha256"]==old["sha256"])
                    for field in ("config","table_sha","donors","recipients","log","data_sha"):
                        require(old[field]==row[field], "Source replay "+field)
                tables[length,b,s,grow] = row["model_time_s"]
                libraries[length,b,s,grow] = row["lib_sha"]
                require(len(row["streams"])==3,"Phase count")
                for phase,stream in enumerate(row["streams"]):
                    require(stream["seed"]==s*100000+phase*1000+700, "Phase seed")
                    require(streams.setdefault((length,b,s,phase),stream)==stream, "Unpaired batches")
                continue
            ident = (row["task"],row["k"],s,row["support"],row["method"]=="fold_grow")
            if path==base:
                originals[ident] = row
            if path==replay:
                old = originals[ident]
                pt_matches += int(row["sha256"]==old["sha256"])
                for field in ("table_sha","pred","correct","query_sha","support_sha","adapt_seed"):
                    require(row[field]==old[field],"Transfer replay "+field)
                for field in ("winner","correct"):
                    require(row["log"][field]==old["log"][field],"Winner replay")
            else:
                hits[(length,*ident)] = row["correct"]
    require(len(hits)==1800 and len(streams)==225, "Coverage")
    prefix = {}
    for length in (20,100):
        matches = []
        for b,s,i in product(range(5),range(5),range(3)):
            current = streams[length,b,s,i]
            match = current["sha256"] == streams[500,b,s,i][f"prefix{length}_sha"]
            require(match == current["prefix_matches_500"],"Stream match flag")
            matches.append(match)
        prefix[length] = sum(matches)
    source = {}
    for length in LENGTHS:
        source[length] = dict(steps=3*length,
            grow_s=sum(v for (n,b,s,g),v in tables.items() if n==length and g),
            static_s=sum(v for (n,b,s,g),v in tables.items() if n==length and not g),
            definitions_equal_to_100=sum(libraries[length,b,s,True]==libraries[100,b,s,True]
                                         for b,s in product(range(5),range(5))))
    return dict(mode=mode,replayed_fits=len(fits),replayed_predictions=1200*len(originals),
                replay_pt_sha_matches_of_650=pt_matches,prefix_matches_of_75=prefix,source=source,
                results=[summarize(hits,plan,k) for k in (100,20)])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--series",nargs=4,type=Path,action="append",required=True,
                   metavar=("BASE","REPLAY","SHORT","LONG"))
    print(json.dumps([audit(*args) for args in p.parse_args().series],indent=2))

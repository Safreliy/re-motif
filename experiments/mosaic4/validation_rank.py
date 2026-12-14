"""Compare complete validation slots by pooled correct counts in the paired grid."""
import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from statistics import mean

from audit import require, manifest, ROOT
from stats import records, PRIMARY, check, key, describe


def evaluate(filename,plan):
    target = set(product(PRIMARY,("c10","c11"),[100],range(5),range(3)))
    hits = {}
    seconds = []
    origins = set()
    for row in records([filename]):
        if row.get("method") not in PRIMARY or row["k"]!=100:
            continue
        require(key(row) in target and key(row) not in hits, f"Unexpected validation row {key(row)}")
        check(row,plan,"validation",None)
        require("winner" in row["log"] and row["n"]==1250,"Incomplete candidate log")
        hits[key(row)] = row["correct"]
        seconds.append(row["seconds"])
        origins.add(row["source"].split("/")[0])
    require(hits.keys()==target and len(origins)==1, "Missing slot rows or mixed source")
    agg = {m:sum(n for ident,n in hits.items() if ident[0]==m) for m in PRIMARY}
    pairs = {(t,s,r):(hits[PRIMARY[0],t,k,s,r]-hits[PRIMARY[1],t,k,s,r])/12.5
             for m,t,k,s,r in sorted(target) if m==PRIMARY[0]}
    return dict(file=filename.name,sha256=sha256(filename.read_bytes()).hexdigest(),
                source=origins.pop(),correct=sum(agg.values()),n=75000,
                paired_mean=sum(agg.values())/750,
                arms={m:n/375 for m,n in agg.items()},delta=describe(pairs),seconds=mean(seconds))


def rank(paths):
    plan = manifest(ROOT/"manifest.json")
    require(1<=len(paths)<=8, "Slot cap")
    slots = [evaluate(path,plan) for path in paths]
    for i,slot in enumerate(slots,1):
        slot["slot"] = i
    require(len({x["sha256"] for x in slots})==len(slots), "Repeated file")
    ordered = sorted(slots,key=lambda x:-x["correct"])
    ties = [x["slot"] for x in ordered if x["correct"]==ordered[0]["correct"]]
    return dict(winner=ties[0] if len(ties)==1 else None,top_slots=ties,ranking=ordered)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs",nargs="+",type=Path,help="Validation JSONL in registered slot order")
    print(json.dumps(rank(parser.parse_args().inputs),indent=2))

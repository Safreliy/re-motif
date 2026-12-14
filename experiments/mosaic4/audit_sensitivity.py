"""Secondary library-seed sensitivity on reused tasks and identical supports."""
import argparse
from itertools import product
import json
from pathlib import Path

from audit import require, ROOT, manifest
from audit_source import check_round
from audit_confirm import PAIRS, paired, reference, settings
from stats import test_indices, key, check, records, PRIMARY, DAG
import numpy as np


def source_libraries(folders):
    tables = {}
    for filename,mode,alias in zip(folders,("spatial","dag"),("f01","h01"),strict=True):
        slots = {}
        fits = {}
        for row in records([filename]):
            cfg = row["config"]
            require((cfg["mode"],cfg["steps"],cfg["population"],cfg["batch"],cfg["pack"])==
                    (mode,300,16,64,8),"Sensitivity configuration")
            seed,grow = row["seed"],cfg["grow"]
            require((seed,grow) not in fits, "Repeated fit")
            parents = set()
            require([g["generation"] for g in row["log"]]==[1,2],"Growth rounds")
            for g in row["log"]:
                check_round(g,grow,parents,16,mode)
            fits[seed,grow] = row["sha256"]
            slots[row["checkpoint"]] = dict(seed=seed,grow=grow,sha256=row["sha256"])
        require(set(fits)==set(product(range(5,20),[True,False])) and len(slots)==30,"Missing library")
        tables[alias] = dict(artifacts=slots)
    return tables


def verify(inputs,source,archives,ks):
    plan = manifest(ROOT/'manifest.json')
    test = test_indices(ROOT/'test.json',plan)
    y = reference(archives,plan,test)
    original = json.loads((ROOT/'validation_source.json').read_text())
    more = source_libraries(source)
    grid = set(product(PAIRS,test,ks,range(20),range(3)))
    got = {}
    for row in records(inputs):
        ident = key(row)
        require(ident in grid and ident not in got, f"Grid {ident}")
        m,t,k,s,r = ident
        settings(row,plan,original if s<5 else more)
        check(row,plan,"test",test)
        pred = np.asarray(row["pred"],dtype=np.uint8)
        require(int((pred==y[t]).sum())==row["correct"],f"Label mismatch {ident}")
        got[ident] = pred
    require(got.keys()==grid, f"Missing {len(grid-got.keys())} runs")
    out = {}
    for label,seeds in (("original",range(5)),("additional",range(5,20)),("pooled",range(20))):
        estimates = []
        for tasks,k,arms in product([["c10all"],[f"c{i}" for i in range(12,20)]],ks,(PRIMARY,DAG)):
            d = paired(got,y,tasks,k,arms,seeds)
            values = list(d["margins"]["seed"].values())
            d["sd_across_seeds"] = float(np.std(values,ddof=1))
            d["positive_seeds"] = int(np.count_nonzero(np.asarray(values)>0))
            for m in arms:
                d[m] = 100*float(np.mean([(got[m,t,k,s,r]==y[t]).mean() for t,s,r in product(tasks,seeds,range(3))]))
            estimates.append(d)
        out[label] = estimates
    return dict(records=len(got),predictions=sum(map(len,got.values())),**out)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archives",nargs=2,type=Path,required=True)
    p.add_argument("--sources",nargs=2,type=Path,required=True)
    p.add_argument("--k",type=int,action="append",required=True)
    p.add_argument("inputs",nargs="+",type=Path)
    args = p.parse_args()
    print(json.dumps(verify(args.inputs,args.sources,args.archives,args.k),indent=2))

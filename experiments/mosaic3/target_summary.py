"""Validate 240 paired packets and 240 archived anchors for protocol 03251f2."""
import argparse
from base64 import b64decode
import json
from pathlib import Path

import numpy as np
import torch

from entropy_codec import transcode
from episodes import load
from export import unpack
from rate_target import METHODS, SEEDS, REPS, TARGETS, table
from rate_summary import check
from stats import interval


def run(root,folder,base,out):
    methods = {}
    contrasts = {}
    elapsed = steps = count = 0
    assert len(list(out.glob("target-*.json.gz"))) == 60
    for method in METHODS:
        cubes = {k:{} for k in ("lambda0","lambda1","target50","target75")}
        for s,seed in enumerate(SEEDS):
            lib,sha = table(folder,method,seed)
            for rep in REPS:
                starts = set()
                files = [base/f"rate-{method}-{seed}-{rep}-{i}.json.gz" for i in (0,3)]
                files += [out/f"target-{method}-{seed}-{rep}-{round(t*100)}.json.gz" for t in TARGETS]
                for name,path,v in zip(cubes,files,(0.,1.,*TARGETS)):
                    row = load(path)
                    assert (row["method"],row["seed"],row["rep"],row["library"])==(method,seed,rep,sha)
                    if name.startswith("target"):
                        assert row["target"] == v
                        steps += row["steps"]
                        elapsed += row["elapsed"]
                    else:
                        assert row["weight"] == v
                    data = check(row,lib,root,starts)
                    for j,info in enumerate(data):
                        model, = unpack(transcode(b64decode(row["packets"][j]["data"]),True)[0])
                        assert (model["W"],model["L"],model["K"],model["C"]) == (64,8,16,5)
                        if method=="hl":
                            assert model["M"]==8
                        info["indices_fraction"] = info["indices_entropy"]/(3 if method=="hl" else 4)
                        info["routes_fraction"] = info["routes_entropy"]/2
                        count += 1
                        for key,value in info.items():
                            cubes[name].setdefault(key,np.full((4,5,3),np.nan))[j,s,rep] = value
                assert len(starts)==1
        methods[method] = {}
        for name,columns in cubes.items():
            assert all(np.isfinite(v).all() for v in columns.values())
            record = {k:float(v.mean()) for k,v in columns.items() if not k.endswith("differences")}
            record.update({k:int(v.sum()) for k,v in columns.items() if k.endswith("differences")})
            record["by_task"] = interval(columns["query"])["margins"]["task"]
            methods[method][name] = record
            if name.startswith("target"):
                for a in ("lambda0","lambda1"):
                    contrasts[f"{method}_{name}-{a}"] = interval(columns["query"]-cubes[a]["query"],8)
    assert steps==12000 and count==480
    return dict(methods=methods,contrasts=contrasts,steps=steps,elapsed=elapsed,
                exact_new_packets=count//2,exact_reused_packets=count//2)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root")
    p.add_argument("libraries",type=Path)
    p.add_argument("--base",type=Path,default=Path("docs/mosaic3/rate-val"))
    p.add_argument("--out",type=Path,default=Path("docs/mosaic3/rate-target"))
    args = p.parse_args()
    torch.set_num_threads(1)
    report = run(args.root,args.libraries,args.base,args.out)
    (args.out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")

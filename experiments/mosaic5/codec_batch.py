"""Build or replay per-bank assessment archives after freeze.

Example (from project root, with unpacked run directories):
    python experiments/mosaic5/codec_batch.py build t100m0 --runs scratch/trainer
    python experiments/mosaic5/codec_batch.py cpu t100m0 --c100 PATH --c10 PATH
"""
import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path
import re
import zipfile

import torch
from codec_archive import build, verify, sha

HERE=Path(__file__).resolve().parent
DOCS=HERE.parents[1]/"docs"/"mosaic5"
METHODS={
    "m":["static","frequency","local_static","local_frequency"],
    "v":["fixed","randomize","free","discrete"],
    "b":["linear_q4","cnn","cnn_aug","iv_static","iv_grow"],
}


def plan_cells(name):
    if name=="q01":
        return list(product(METHODS["m"],["c10","c11"],range(5),[100],range(3)))
    match=re.fullmatch(r"t(100|020|500|000)([mvb])([0-4])",name)
    if not match:
        raise ValueError(name)
    k,family,seed=match.groups()
    k=int(k)
    tasks=["c10all"]+([] if k==500 else ["c"+str(j) for j in range(12,20)])
    return list(product(METHODS[family],tasks,[int(seed)],[k],range(3 if k else 1)))


def validate(name,archive):
    cells=plan_cells(name)
    with zipfile.ZipFile(archive) as src:
        items=json.loads(src.read("index.json"))
        assert len(items)==len(cells)
        stored=[]
        for row in items:
            m=row["meta"]
            assert m["split"]==("confirm" if name=="q01" else "test") and row["raw"]==m["id"]+".json"
            assert m["n"]==(10000 if m["task"]=="c10all" else 500)
            stored.append(tuple(m[k] for k in ("method","task","bank","k","support")))
        assert Counter(stored)==Counter(cells)
        print(name,len(items),"maps",sum(row["meta"]["n"] for row in items),"predictions",
            "bytes",archive.stat().st_size,"SHA256",sha(archive.read_bytes()),flush=True)


def execute(args):
    torch.set_num_threads(args.threads)
    inputs={}
    for name in args.names:
        plan_cells(name)
        args.raw=args.runs/name
        args.archive=args.dest/(name+".zip")
        family="m" if name=="q01" else name[4]
        args.methods=METHODS[family]
        args.pt=args.pt_runs/name if args.pt_runs else None
        args.k=None
        args.split="confirm" if name=="q01" else "test"
        if args.command=="build":
            args.dest.mkdir(exist_ok=True,parents=True)
            build(args)
        validate(name,args.archive)
        if args.command=="cpu":
            args.replay_methods=None
            args.supports=None
            suffix=""
            if args.subset in ("spatial","local"):
                assert family=="m"
                args.replay_methods=args.methods[:2] if args.subset=="spatial" else args.methods[2:]
                suffix="-"+args.subset
            if args.subset in ("first","rest"):
                assert family!="m" and name[-1]=="0" and name[1:4]=="100"
                args.supports=[0] if args.subset=="first" else [1,2]
                suffix="-"+args.subset
            args.logs.mkdir(exist_ok=True,parents=True)
            args.verify=args.logs/(name+suffix+".json")
            verify(args,inputs=inputs)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=("build","index","cpu"))
    p.add_argument("names",nargs="+")
    p.add_argument("--runs",type=Path,default=HERE/"runs")
    p.add_argument("--pt-runs",type=Path)
    p.add_argument("--splits",type=Path,default=DOCS/"splits.json")
    p.add_argument("--dest",type=Path,default=DOCS/"codec")
    p.add_argument("--logs",type=Path,default=DOCS/"codec-cpu")
    p.add_argument("--subset",choices=["all","spatial","local","first","rest"],default="all")
    p.add_argument("--c100",type=Path)
    p.add_argument("--c10",type=Path)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--batch",type=int,default=512)
    p.add_argument("--channels-last",action="store_true")
    execute(p.parse_args())

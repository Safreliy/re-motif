"""Post-selection dev-only crossover of frozen coefficients and final addresses.

Within a seed, four sources of coefficients (including no changes) are crossed
with three sources of routes. CE5r also adds the other domain's learned
coefficients and routes on the same groups. No retraining or test access.
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

from .__main__ import load_model, sha, encode, save_json
from .maps import apply_map, restore_model, REVISION
from .pairs import read

SOURCES = {"pg5r":("pg","both_contrast","random_gain_contrast","gain_contrast"),
           "fiqa5r":("fiqa","both_contrast","random_gain_contrast","gain_contrast"),
           "fiqa11r":("fiqa","axes","axes_random","axes_only")}
COEFF = ("none","learned","random","identity")
ROUTE = ("none","learned","random")
SEEDS = (81,82,83)


def assemble(weights,routes):
    if not weights and not routes:
        return None
    ref = weights or routes
    if weights and routes:
        for k in ("width","revision","seed"):
            if weights[k]!=routes[k]:
                raise ValueError("incompatible "+k)
        if set(weights["layers"])!=set(routes["layers"]):
            raise ValueError("different layers")
    out = {}
    for i in ref["layers"]:
        w = weights["layers"][i] if weights else {}
        r = routes["layers"][i] if routes else {}
        if w and r and ("group" in w or "group" in r or weights["domain"]!=routes["domain"]):
            if not torch.equal(w["group"],r["group"]):
                raise ValueError("different group partition")
        layer = {k:v for k,v in w.items() if k!="route"}
        if routes:
            layer["route"] = r["route"]
            if "group" in r:
                layer["group"] = r["group"]
        out[i] = layer
    return dict(ref,layers=out,method="factorial")


def sources(root,run,seed):
    domain,*methods = SOURCES[run]
    folder = root/run
    report = json.loads((folder/"summary.json").read_text("utf-8"))
    entries = {"none":None}
    files = {}
    for k,m in zip(COEFF[1:],methods):
        tag = f"{m}.{seed}"
        path = folder/(tag+".pt")
        digest = sha(path)
        if digest!=report["runs"][tag]["map_sha256"]:
            raise ValueError("changed source "+str(path))
        entries[k] = torch.load(path,weights_only=True,map_location="cpu")
        if entries[k]["domain"]!=domain or entries[k]["seed"]!=seed:
            raise ValueError("wrong source "+str(path))
        files[k] = dict(path=str(path),sha256=digest,dev=report["runs"][tag]["dev"])
    return entries,files


def main(args):
    out = Path(args.out)
    report = dict(revision=REVISION,seeds=SEEDS,index="fixed",split="dev",
                  code_sha256=sha(Path(__file__)),domains={})
    if not args.check_only:
        from mosaic8.search.evaluate import evaluate
        out.mkdir(parents=True,exist_ok=True)
        model = load_model(args.model,"cuda")
        tok = AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    for run in SOURCES:
        domain = SOURCES[run][0]
        section = dict(domain=domain,inputs={},origins={},runs={})
        report["domains"][run] = section
        if not args.check_only:
            files = [Path(args.data)/domain/(k+".jsonl") for k in ("docs","dev")]
            idx = Path(args.cache)/domain/"docs.npy"
            section["inputs"] = {str(path):sha(path) for path in [*files,idx]}
            docs,queries = map(read,files)
            index = np.load(idx)
        for seed in SEEDS:
            maps,original = sources(Path(args.ce),run,seed)
            coeff,route = COEFF,ROUTE
            if run.endswith("5r"):
                peer = "pg5r" if domain=="fiqa" else "fiqa5r"
                cross,files_peer = sources(Path(args.ce),peer,seed)
                maps["foreign"],original["foreign"] = cross["learned"],files_peer["learned"]
                coeff,route = COEFF+("foreign",),ROUTE+("foreign",)
            section["origins"][seed] = original
            for c,r in itertools.product(coeff,route):
                spec = assemble(maps[c],maps[r])
                if args.check_only or (spec is None and seed!=SEEDS[0]):
                    continue
                if spec:
                    apply_map(model,spec)
                else:
                    restore_model(model)
                name = f"{run}.{seed}.{c}.{r}"
                q = encode(model,tok,queries,batch=64)
                path = out/(name+".jsonl")
                result = evaluate(docs,queries,index,q,path)
                if c not in ("none","foreign") and (c==r or (c=="identity" and r=="none")):
                    dev = original[c]["dev"]
                    if any(abs(result[m]-dev[m])>1e-10 for m in ("ndcg10","recall50")):
                        raise ValueError("source did not replay "+name)
                section["runs"][name] = dict(seed=seed,coeff=c,route=r,metrics=result,
                                             ranks=path.name,sha256=sha(path))
                print(name,result,flush=True)
            if not args.check_only:
                save_json(out/"factorial.json",report)
            print("checked",run,seed,flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ce",default="ce")
    p.add_argument("--out",default="diag/ce_factorial")
    p.add_argument("--cache",default="cache")
    p.add_argument("--data",default="data")
    p.add_argument("--model",default="../bge-m3")
    p.add_argument("--check_only",action="store_true")
    main(p.parse_args())

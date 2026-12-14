"""Audit packed v08 heads independently and report paired comparisons."""
import argparse
from base64 import b64decode
from pathlib import Path
import json

import numpy as np
import torch

import data
from address_results import static
from address_val import REPS,SEEDS
from episode_val import VALID,eval_batch
from episodes import load
from head_bits import MODES,budget,unpack,infer
from rate_val import table
from stats import interval


def check(root,folder,out):
    methods = [p+m for p in ("hl_","direct_") for m in MODES]
    metrics = {m:np.full((4,len(SEEDS),len(REPS),4),np.nan) for m in methods}
    info = {}
    errors = []
    steps = 0
    sec = 0.
    q,yq,held,query = eval_batch(root,None)
    for s,seed in enumerate(SEEDS):
        lib,sha = table(folder,"hl",seed)
        for rep in REPS:
            x,y,support,ids = eval_batch(root,rep)
            assert not held & support
            record = load(out/f"heads-{seed}-{rep}.json.gz")
            assert (record["seed"],record["rep"],record["library"])==(seed,rep,sha)
            assert (record["ids"],record["query"])==(ids,query)
            runs = record["runs"]
            assert set(runs)==set(methods)
            assert len({v["init"] for v in runs.values() if v["hl"]})==1
            for mode in MODES:
                assert runs["hl_"+mode]["start"]==runs["direct_"+mode]["start"]
            for name,v in runs.items():
                sec += v["elapsed"]
                steps += v["steps"]
                assert v["steps"]==(0 if name=="direct_fixed" else 200)
                hl,mode = v["hl"],v["mode"]
                if mode!="fp32":
                    assert all(k.endswith("logits") for k in v["params"])
                packet = b64decode(v["packet"],validate=True)
                assert len(packet)*8==budget(hl,mode,4,2)["total"]
                assert packet[:4]==b"AH3\x02"
                rows = unpack(packet)
                assert len(rows)==4
                for key,inputs,labels,field in (("pred",q,yq,"correct"),("support_pred",x,y,"support")):
                    got = static(rows,inputs).argmax(-1).numpy()
                    assert np.array_equal(got,v[key])
                    assert np.array_equal((got==labels.numpy()).sum(1),v[field])
                    for j,row in enumerate(rows):
                        assert row["mode"]==mode and row["hier"]==hl
                        assert np.array_equal(row["classes"],data.classes(root,"cifar",VALID[j]))
                        if "bank" in row:
                            np.testing.assert_array_equal(row["bank"],lib["bank"].numpy())
                        if hl:
                            np.testing.assert_array_equal(row["defs"],lib["defs"].numpy())
                        other = infer(row,inputs[j].numpy()).argmax(-1)
                        for ix in np.flatnonzero(other!=got[j]):
                            errors.append([key,seed,rep,name,VALID[j],int(ix),int(got[j,ix]),int(other[ix])])
                for j,row in enumerate(rows):
                    live = len(np.unique(row["indices"])) if hl else 0
                    used = len(np.unique(row["codes"])) if "codes" in row else 0
                    metrics[name][j,s,rep] = (v["correct"][j]/5,v["support"][j],live,used)
                info.setdefault(name,dict(params=v["params"],cost={
                    n:budget(hl,mode,n,2) for n in (1,16,100)}))
                assert info[name]["params"]==v["params"]
    assert steps==70000
    for name,cube in metrics.items():
        info[name].update(query=interval(cube[...,0]),support=interval(cube[...,1]),
                          live=float(cube[...,2].mean()),used=float(cube[...,3].mean()))
    pairs = [("hl_l0","direct_ternary")]
    pairs.extend((p+a,p+b) for p in ("hl_","direct_") for a,b in (
        ("l0","fp32"),("ternary","fp32"),("l0","ternary"),("l0","fixed")))
    pairs.extend(("hl_"+m,"direct_"+m) for m in MODES)
    delta = {f"{a}-{b}":interval(metrics[a][...,0]-metrics[b][...,0],family=len(pairs))
             for a,b in pairs}
    return dict(methods=info,contrasts=delta,elapsed=sec,steps=steps,
                verified_dense_predictions=dict(query=800000,support=160000),
                sparse_differences=errors)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root")
    p.add_argument("libraries",type=Path)
    p.add_argument("--out",type=Path,default=Path("docs/mosaic3/address-val"))
    args = p.parse_args()
    torch.set_num_threads(1)
    result = check(args.root,args.libraries,args.out)
    (args.out/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")

"""Independent address-head packet replay and crossed contrasts, source-only."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import data
from head_bits import MODES,budget,unpack,infer
from model import Static
from probe import images
import reference
from stats import interval
from switches import ids,library,SEEDS,REPS,TASKS


def static(rows,x):
    """Recreate the exact FP32 GEMM execution order, using only decoded indices."""
    head,bias = [torch.from_numpy(np.stack([r[k] for r in rows])) for k in ("head","bias")]
    if not rows[0]["hier"]:
        return x.bmm(head)+bias[:,None]
    a = np.zeros((len(rows),rows[0]["L"],64,128),np.float32)
    b = np.zeros((len(rows),rows[0]["L"],128,64),np.float32)
    i = np.arange(64)
    for t,row in enumerate(rows):
        weights = reference.decode(row).astype(np.float32)
        for l,(src,dst) in enumerate(reference.wiring(row)):
            for j in (0,1):
                a[t,l,i,2*i+j] = weights[l,:,0,j,0]
                a[t,l,src,2*i+j] = weights[l,:,0,j,1]
                b[t,l,2*i+j,i] = weights[l,:,1,0,j]
                b[t,l,2*i+j,dst] = weights[l,:,1,1,j]
    aa = torch.from_numpy(a.transpose(0,1,3,2).copy()).transpose(-1,-2)
    bb = torch.from_numpy(b)/2**.5
    return Static(aa,bb,head,bias)(x)


def summarize(root,out,source):
    names = [prefix+m for prefix in ("hl_","direct_") for m in MODES]
    result = {}
    metrics = {name:[] for name in names}
    samples = [ids(root,rep) for rep in REPS]
    steps,sec = 0,0.
    errors = []
    q,yq = images(root,TASKS,split="val")
    for seed in SEEDS:
        lib = library(source,seed)
        for rep in REPS:
            x,y = images(root,TASKS,20,rep=rep)
            meta = json.loads(gzip.decompress((out/f"heads-{seed}-{rep}.json.gz").read_bytes()))
            assert meta["samples"] == samples[rep]
            records = meta["records"]
            assert set(records) == set(names)
            assert len({r["init"] for r in records.values() if r["hl"]})==1
            for mode in MODES:
                assert records["hl_"+mode]["start"] == records["direct_"+mode]["start"]
            for name,r in records.items():
                hl,mode = r["hl"],r["mode"]
                assert (r["seed"],r["rep"],r["steps"]) == (seed,rep,200 if hl or mode!="fixed" else 0)
                steps += r["steps"]
                sec += r["elapsed"]
                payload = (out/f"{name}-{seed}-{rep}.ah3").read_bytes()
                assert hashlib.sha256(payload).hexdigest() == r["packet"]
                assert r["cost"] == budget(hl,mode,4) and len(payload)*8==r["cost"]["total"]
                rows = unpack(payload)
                assert len(rows)==4
                if mode!="fp32":
                    assert all(k.endswith("logits") for k in r["params"])
                for key,inputs,labels,correct in (("predictions",q,yq,"correct"),("support",x,y,"train")):
                    expected = np.array(r[key])
                    got = static(rows,inputs).argmax(-1).numpy()
                    assert np.array_equal(got,expected), (name,seed,rep,key,(got!=expected).sum())
                    assert np.array_equal((got==labels.numpy()).sum(1),r[correct])
                    for j,row in enumerate(rows):
                        if "bank" in row:
                            np.testing.assert_array_equal(row["bank"],lib["bank"])
                        if hl:
                            np.testing.assert_array_equal(row["defs"],lib["defs"])
                        assert np.array_equal(row["classes"],data.classes(root,"cifar",TASKS[j]))
                        other = infer(row,inputs[j].numpy()).argmax(-1)
                        for idx in np.flatnonzero(other!=expected[j]):
                            errors.append([name,seed,rep,TASKS[j],key,int(idx),
                                           int(expected[j,idx]),int(other[idx])])
                for j,row in enumerate(rows):
                    live = len(np.unique(row["indices"])) if hl else 0
                    quant = mode in ("l0","ternary")
                    used = len(np.unique(row["codes"])) if quant else 0
                    changed = r["changed"][j]/325 if quant else 0.
                    metrics[name].append((r["correct"][j]/5,r["train"][j],live,used,changed))
                result.setdefault(name,dict(cost={n:budget(hl,mode,n) for n in (1,16,100)},params=r["params"]))
                assert result[name]["params"] == r["params"]
    cubes = {}
    assert steps == 33600
    for name,values in metrics.items():
        matrix = np.array(values)
        cubes[name] = matrix[:,0].reshape(8,3,4).transpose(2,0,1)
        support,live,used,changed = matrix[:,1:].mean(0)
        result[name].update(query=interval(cubes[name]),support=support,live=live,
                            used_codes=used,changed=changed)
    contrasts = [(p+a,p+b) for p in ("hl_","direct_") for a,b in (
                ("l0","fp32"),("ternary","fp32"),("l0","ternary"),("l0","fixed"))]
    contrasts += [("hl_"+m,"direct_"+m) for m in MODES]
    delta = {f"{a}-{b}":interval(cubes[a]-cubes[b],family=12) for a,b in contrasts}
    return dict(methods=result,contrasts=delta,steps=steps,elapsed=sec,predictions=384000,
                support=76800,dense_differences=0,sparse_differences=errors)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root")
    p.add_argument("--out",type=Path,default=Path("docs/mosaic3/address-head"))
    p.add_argument("--source",type=Path,default=Path("docs/mosaic3/probe"))
    args = p.parse_args()
    torch.set_num_threads(1)
    result = summarize(args.root,args.out,args.source)
    (args.out/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")

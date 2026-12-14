"""Validation-only branch ablations in FP64. Prespecification 57d3f87."""
import argparse
from base64 import b64decode
import json
from pathlib import Path

import numpy as np
import torch

from head_bits import unpack
from signal_val import REPS, SEEDS, VALID, eval_batch, load, restore
from stats import interval


def body(row,x):
    w = row["W"]
    assert row["L"]==8 and w==64
    block = np.asarray(row["bank"],float)[row["defs"][row["indices"]]]
    h = x.astype(float)
    for i,layer in enumerate(block):
        step = 1 << (i%4)
        offsets = np.array([step,1 if step!=1 else 2,17,33])
        sources = (np.arange(w)+offsets[row["routes"][i]])%w
        ports = np.stack((h,h[:,sources]),axis=2)
        mid = np.tanh(np.einsum("nwi,woi->nwo",ports,layer[:,0]))
        contributions = np.einsum("nwi,woi->nwo",mid,layer[:,1])
        h = np.tanh((contributions[:,:,0]+np.roll(contributions[:,:,1],step,axis=1))/np.sqrt(2))
    return h


def score(z,y):
    pred = z.argmax(1)
    ce = np.logaddexp.reduce(z,axis=1)-z[np.arange(len(y)),y]
    return [float((pred==y).mean()*100),float(ce.mean())]


def eval_pair(m,d,x,y):
    x = np.asarray(x,dtype=float)
    h = body(m,x)
    b,w = m["bias"].astype(float),m["head"].astype(float)
    z = (x+h)@w/np.sqrt(2)+b
    a = x@w/np.sqrt(2)
    c = h@w/np.sqrt(2)
    zx,zh = a+b,c+b
    d0 = x@d["head"]+d["bias"]
    logits = dict(mix=z,x=zx,h=zh,d0=d0)
    residual = float(np.abs(z-(zx+zh-b)).max())
    assert residual<1.e-10
    norm = lambda v:float(np.linalg.norm(v-v.mean(1,keepdims=True),axis=1).mean())
    return logits,dict(max_error=residual,norm_x=norm(a),norm_h=norm(c),
                       scores={k:score(t,y) for k,t in logits.items()})


def run(root,base,out):
    x,y,_,query = eval_batch(root,None)
    pairs = (("x","mix"),("h","mix"),("x","d0"),("x","h"))
    records = []
    for seed in SEEDS:
        for rep in REPS:
            m = load(out/f"signal-mix-{seed}-{rep}.json.gz")
            d = load(base/f"heads-{seed}-{rep}.json.gz")
            assert m["query"]==d["query"]==query and m["ids"]==d["ids"]
            assert m["library"]==d["library"] and m["name"]=="mix"
            assert m["seed"]==d["seed"]==seed and m["rep"]==d["rep"]==rep
            direct = d["runs"]["direct_fp32"]
            models,mix = restore(b64decode(m["packet"],validate=True))
            controls = unpack(b64decode(direct["packet"],validate=True))
            assert mix and len(models)==len(controls)==4 and m["start"]==direct["start"]
            for j,k in enumerate(VALID):
                np.testing.assert_array_equal(models[j]["class_ids"],controls[j]["classes"])
                z,info = eval_pair(models[j],controls[j],x[j].numpy(),y[j].numpy())
                pred = {n:v.argmax(1) for n,v in z.items()}
                diff = {a+"-"+b:float(100*np.mean(pred[a]!=pred[b])) for a,b in pairs}
                info.update(task=k,seed=seed,rep=rep,disagree=diff,
                    fp32_mix=int((pred["mix"]!=m["pred"][j]).sum()),
                    fp32_direct=int((pred["d0"]!=direct["pred"][j]).sum()))
                records.append(info)
    assert len(records)==200
    methods = {}
    for name in ("x","h","mix","d0"):
        values = np.array([r["scores"][name] for r in records]).reshape(10,5,4,2)
        methods[name] = values.transpose(2,0,1,3)
    contrasts = {}
    for a,b in pairs[:-1]:
        delta = methods[a]-methods[b]
        contrasts[a+"-"+b] = dict(accuracy=interval(delta[...,0],6),ce=interval(delta[...,1],6))
    return dict(methods={k:v.mean((0,1,2)).tolist() for k,v in methods.items()},contrasts=contrasts,
        disagreements={k:float(np.mean([r["disagree"][k] for r in records]))
                       for k in records[0]["disagree"]},
        norms={n:float(np.mean([r[n] for r in records])) for n in ("norm_x","norm_h")},
        max_error=max(r["max_error"] for r in records),
        differences={n:sum(r[n] for r in records) for n in ("fp32_mix","fp32_direct")},
        records=records)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root")
    p.add_argument("--base",type=Path,default=Path("docs/mosaic3/address-val"))
    p.add_argument("--out",type=Path,default=Path("docs/mosaic3/signal-val"))
    args = p.parse_args()
    torch.set_num_threads(1)
    result = run(args.root,args.base,args.out)
    (args.out/"branches.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")

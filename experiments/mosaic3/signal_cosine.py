"""Descriptive centered branch cosines and disagreement under class-frequency independence."""
import argparse
from base64 import b64decode
import json
from pathlib import Path

import numpy as np
import torch

from signal_branches import body
from signal_val import SEEDS,REPS,VALID,eval_batch,load,restore
from stats import interval


def measure(row,inputs):
    x = inputs.astype(float)
    h = body(row,x)
    w = row["head"].astype(float)
    a,c = x@w/np.sqrt(2),h@w/np.sqrt(2)
    px,ph = [(b+row["bias"]).argmax(1) for b in (a,c)]
    a -= a.mean(axis=1,keepdims=True)
    c -= c.mean(axis=1,keepdims=True)
    norm_a,norm_c = [np.linalg.norm(v,axis=1) for v in (a,c)]
    mask = (norm_a*norm_c)>0
    cos = np.sum(a[mask]*c[mask],axis=1)/(norm_a[mask]*norm_c[mask])
    actual = np.mean(px!=ph)
    fx,fh = [np.bincount(v,minlength=5)/len(x) for v in (px,ph)]
    expected = 1-fx@fh
    return dict(cosine=float(cos.mean()),zero_x=float(np.mean(norm_a==0)),
        zero_h=float(np.mean(norm_c==0)),zero_either=float(np.mean(~mask)),
        disagreement=float(100*actual),independent=float(100*expected),delta=float(100*(actual-expected)))


def audit(root,out):
    data = []
    q,_,_,query = eval_batch(root,None)
    for seed in SEEDS:
        for rep in REPS:
            item = load(out/f"signal-mix-{seed}-{rep}.json.gz")
            x,_,_,ids = eval_batch(root,rep)
            assert item["ids"]==ids and item["query"]==query
            rows,mix = restore(b64decode(item["packet"]))
            assert mix
            for j,k in enumerate(VALID):
                data.append(dict(seed=seed,rep=rep,task=k,query=measure(rows[j],q[j].numpy()),
                                 support=measure(rows[j],x[j].numpy())))
    stats = {}
    for field in ("query","support"):
        stats[field] = {key:interval(np.array([r[field][key] for r in data]).reshape(
            len(SEEDS),len(REPS),4).transpose(2,0,1)) for key in data[0][field]}
    base = json.loads((out/"branches.json").read_text())
    np.testing.assert_allclose(stats["query"]["disagreement"]["mean"],base["disagreements"]["x-h"])
    return dict(summary=stats,records=data)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root")
    p.add_argument("--out",type=Path,default=Path("docs/mosaic3/signal-val"))
    args = p.parse_args()
    torch.set_num_threads(1)
    results = audit(args.root,args.out)
    (args.out/"cosine.json").write_text(json.dumps(results,indent=2,allow_nan=False)+"\n")

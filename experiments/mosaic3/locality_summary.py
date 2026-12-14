"""Paired effect of losing grid locality. Do not treat orders as independent subjects."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import torch

from head_bits import unpack
from locality import permutations,ROUTES
from probe import images
from stats import interval
from switches import SEEDS,REPS,TASKS,digest,library,ids


def distances(row,p):
    i = np.arange(64)
    p = np.asarray(p)
    ds = []
    for l,r in enumerate(row):
        d = 2**l
        shifts = np.array([d,2 if d==1 else 1,17,33])
        b = p[(i+shifts[r])%64]
        ds.append(np.abs(p//8-b//8)+np.abs(p%8-b%8))
    return np.stack(ds)


def audit(root,out,source,orders,controls):
    fields = ("query","support","changed","distance","nearest")
    data = {r:{k:np.full((4,len(SEEDS),len(REPS),4),np.nan) for k in fields} for r in ROUTES}
    q,yq = images(root,TASKS,split="val")
    samples = [ids(root,r) for r in REPS]
    steps = seen = 0
    elapsed = last_error = 0.
    for s,seed in enumerate(SEEDS):
        table = library(source,seed)
        for rep in REPS:
            x,y = images(root,TASKS,20,rep=rep)
            images64 = np.concatenate((x.numpy(),q.numpy()),axis=1).astype(np.float64)
            heads = unpack((controls/f"direct_fp32-{seed}-{rep}.ah3").read_bytes())
            a,b = (np.stack([h[k] for h in heads]).astype(np.float64) for k in ("head","bias"))
            base = images64@a+b[:,None]
            starts = set()
            routes = {r:set() for r in ROUTES}
            for index,p in enumerate(orders):
                changed = images64[:,:,p]@a[:,p]+b[:,None]
                err = float(np.max(np.abs(base-changed)))
                assert err<1e-10 and np.array_equal(base.argmax(-1),changed.argmax(-1))
                if index:
                    last_error = max(last_error,err)
                    seen += int(np.prod(changed.shape[:-1]))
                blob = (out/f"locality-{seed}-{rep}-{index}.json.gz").read_bytes()
                entry = json.loads(gzip.decompress(blob))
                assert (entry["seed"],entry["rep"],entry["p"])==(seed,rep,p)
                assert entry["samples"]==samples[rep] and entry["library"]==digest(table["bank"],table["defs"])
                for r,item in entry["runs"].items():
                    starts.add(item["start"])
                    routes[r].add(item["init"])
                    assert item["steps"]==200 and item["route"]==r
                    steps += item["steps"]
                    elapsed += item["elapsed"]
                    for field,correct,target in (("pred","correct",yq),("support_pred","train",y)):
                        assert np.array_equal((np.array(item[field])==target.numpy()).sum(1),item[correct])
                    for j in range(len(TASKS)):
                        ids_used = np.array(item["routes"][j])
                        ds = distances(ids_used,p)
                        metrics = dict(query=item["correct"][j]/5,support=item["train"][j],
                            distance=ds.mean(),nearest=100*(ds==1).mean(),
                            changed=100*(ids_used!=item["initial"][j]).mean())
                        for k,v in metrics.items():
                            data[r][k][j,s,rep,index] = v
            assert len(starts)==1 and all(len(v)==1 for v in routes.values())
            assert routes["random"]==routes["learned"]
    assert steps==57600 and seen==172800
    result = {}
    for r,measurements in data.items():
        result[r] = {}
        for k,x in measurements.items():
            result[r][k] = dict(each=x.mean((0,1,2)).tolist(),base=interval(x[:,:,:,0]),
                                shuffled=interval(x[:,:,:,1:].mean(-1)))
    delta = {}
    for r in ("fixed","random"):
        diff = data["learned"]["query"]-data[r]["query"]
        effects = diff[:,:,:,1:]-diff[:,:,:,:1]
        each = effects.mean((0,1,2))
        delta[r] = dict(original=interval(diff[:,:,:,0]),shuffled=interval(diff[:,:,:,1:].mean(-1)),
                     contrast=interval(effects.mean(-1),family=2),each=each.tolist(),
                     span=[float(each.min()),float(each.max())])
    return dict(methods=result,delta=delta,steps=steps,elapsed=elapsed,direct_predictions=seen,
                max_direct_error=last_error)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root")
    parser.add_argument("--out",type=Path,default=Path("docs/mosaic3/locality"))
    parser.add_argument("--source",type=Path,default=Path("docs/mosaic3/probe"))
    parser.add_argument("--orders",type=Path,default=Path("docs/mosaic3/locality/orders.json"))
    parser.add_argument("--controls",type=Path,default=Path("docs/mosaic3/address-head"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    record = audit(args.root,args.out,args.source,permutations(args.orders),args.controls)
    (args.out/"summary.json").write_text(json.dumps(record,indent=2,allow_nan=False)+"\n")

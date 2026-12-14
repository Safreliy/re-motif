"""Audit episode schedules, frozen library identities, predictions, budgets and intervals."""
import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import torch

from bits import count
from episodes import digest,load,rms
from episode_val import (VALID,SEEDS,REPS,TRAINED,METHODS,schedule,init,eval_batch,frozen)
from model import Mosaic
from probe import seed_for
from stats import interval


def audit(root,out):
    seconds = np.zeros(3)
    steps = np.zeros(4,dtype=int)
    banks = {m:[] for m in METHODS}
    cubes = {(kind,m):np.full((4,len(SEEDS),len(REPS),3),np.nan)
             for kind in ("trained","fixed") for m in METHODS}
    q = eval_batch(root,None)
    assert q[1].shape == (4,500)
    fixed_heads = set()
    for s,seed in enumerate(SEEDS):
        expected_ids = schedule(root,seed)[3]
        before = init(seed,0,0).library()
        histories = {}
        for method in TRAINED:
            row = load(out/f"source-{seed}-{method}.json.gz")
            assert (row["seed"],row["method"]) == (seed,method)
            assert row["ids"]==expected_ids and row["init"]==digest(before["bank"],before["defs"])
            assert row["steps_map"]==1440 and row["steps_library"]==72
            seconds[0]+=row["elapsed"]
            steps[:2]+=[row["steps_map"],row["steps_library"]]
            histories[method] = [v["start"] for v in row["history"]]
            assert len(histories[method])==72
        assert histories["reset_query"]==histories["reset_support"]
        assert histories["reset_query"][0]==histories["persistent"][0]
        target = frozen(out,seed,"reset_query")
        for method in METHODS:
            table = frozen(out,seed,method)
            if method.startswith("rms"):
                assert torch.equal(table["defs"],before["defs"])
                torch.testing.assert_close(rms(target["bank"]),rms(table["bank"]))
            if method=="rms_rows":
                torch.testing.assert_close(target["bank"].norm(dim=1),table["bank"].norm(dim=1))
            banks[method].append(dict(seed=seed,rms=float(rms(table["bank"])),
                changed=int((before["defs"]!=table["defs"]).flatten(1).any(1).sum()),
                unique=int(torch.unique(table["defs"].flatten(1),dim=0).shape[0])))
            for rep in REPS:
                x = eval_batch(root,rep)
                assert x[1].shape==(4,100)
                for kind,head in (("trained",True),("fixed",False)):
                    r = load(out/f"{kind}-{seed}-{method}-{rep}.json.gz")
                    assert (r["method"],r["seed"],r["rep"],r["head"])==(method,seed,rep,head)
                    assert r["library"]==digest(table["bank"],table["defs"])
                    assert r["query"]==q[3] and r["ids"]==x[3]
                    assert r["steps"]==200
                    steps[2+int(not head)]+=r["steps"]
                    seconds[1+int(not head)]+=r["elapsed"]
                    initial = Mosaic(T=4,hier=True,route="learned",library=table,head=head,
                        map_seed=[seed_for("map","cifar",k,seed,rep) for k in VALID],seed=seed)
                    assert digest(initial.addr_logits,initial.route_logits)==r["start"]
                    assert digest(initial.head,initial.bias)==r["init_head"]
                    if not head:
                        fixed_heads.add(r["init_head"])
                    for label,pred,score in ((q[1],"pred","correct"),(x[1],"support_pred","support")):
                        a = np.array(r[pred])
                        assert a.shape==label.shape and np.isin(a,np.arange(5)).all()
                        assert np.array_equal((a==label.numpy()).sum(1),r[score])
                    cubes[kind,method][:,s,rep] = np.stack(
                        (np.array(r["correct"])/5,r["support"],r["live"]),axis=-1)
    assert len(fixed_heads)==1 and steps.tolist()==[43200,2160,50000,50000]
    results = {}
    contrasts = {}
    order = ("reset_query","reset_support","persistent","rms","rms_rows")
    for kind in ("trained","fixed"):
        results[kind] = {}
        for method in METHODS:
            arr = cubes[kind,method]
            results[kind][method] = dict(query=interval(arr[:,:,:,0]),
                support=interval(arr[:,:,:,1]),live=interval(arr[:,:,:,2]))
        for a,b in combinations(order,2):
            delta = cubes[kind,a][:,:,:,0]-cubes[kind,b][:,:,:,0]
            contrasts[f"{kind}_{a}-{b}"] = interval(delta,family=20)
    prices = {}
    for head in ("trained","fixed"):
        cfg = dict(W=64,L=4,C=5,K=16,M=32,hier=True,train_head=head=="trained",route="learned")
        prices[head] = {n:count(cfg,n) for n in (1,16,100)}
    source = int((steps[0]+2*steps[1])*1200)
    transfer = int((steps[2]+steps[3])*400)
    assert source+transfer==97024000
    return dict(methods=results,contrasts=contrasts,seconds=seconds.tolist(),steps=steps.tolist(),
                exposures=dict(source=source,transfer=transfer),banks=banks,
                query_predictions=1000000,support_predictions=200000,price=prices,
                fixed_head_sha256=next(iter(fixed_heads)))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root")
    p.add_argument("--out",type=Path,default=Path("docs/mosaic3/episode-val"))
    args = p.parse_args()
    torch.set_num_threads(1)
    result = audit(args.root,args.out)
    (args.out/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")

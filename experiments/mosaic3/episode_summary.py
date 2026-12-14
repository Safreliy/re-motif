"""Reconstruct every transfer task with independent NumPy inference and summarize."""
import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import torch

import reference
from episodes import (METHODS,SEEDS,TRAINED,TRANSFER,checks,digest,frozen,
                      load,new_map,rms,schedule)
from model import Mosaic
from probe import images,seed_for
from stats import interval


def check(root,out):
    samples = checks(root)
    q,yq = images(root,TRANSFER,split="val")
    metrics = ("correct","support","live")
    scores = {k:{m:np.full((4,len(SEEDS),3),np.nan) for m in metrics} for k in METHODS}
    journal = {k:[] for k in METHODS}
    seconds,steps = np.zeros(2),np.zeros(3,dtype=int)
    mismatches = []
    for s,seed in enumerate(SEEDS):
        original = new_map(seed,0,0).library()
        start_id = digest(original["bank"],original["defs"])
        _,ids = schedule(root,seed)
        histories = {}
        for name in TRAINED:
            source = load(out/f"source-{seed}-{name}.json.gz")
            assert source["seed"] == seed and source["method"] == name
            assert source["ids"] == ids and source["init"] == start_id
            assert source["steps_map"] == 1440 and source["steps_library"] == 72
            seconds[0] += source["elapsed"]
            steps[:2] += (source["steps_map"],source["steps_library"])
            history = source["history"]
            assert len(history)==72
            histories[name] = [ep["init"] for ep in history]
        assert histories["reset_support"] == histories["reset_query"]
        assert histories["persistent"][0] == histories["reset_query"][0]
        for name in METHODS:
            parent = "reset_query" if name=="rms" else name
            source = load(out/f"source-{seed}-{parent}.json.gz")
            table = frozen(source,name)
            changed = int((table["defs"]!=original["defs"]).flatten(1).any(1).sum())
            history = source["history"]
            journal[name].append(dict(seed=seed,rms=rms(table["bank"]).item(),changed=changed,
                unique=len(torch.unique(table["defs"].flatten(1),dim=0)),
                outer_ce=None if name=="rms" else np.mean([h["outer_ce"] for h in history[-9:]])))
            for rep in range(3):
                transfer = load(out/f"transfer-{seed}-{name}-{rep}.json.gz")
                assert (transfer["method"],transfer["seed"],transfer["rep"]) == (name,seed,rep)
                assert transfer["library"] == digest(table["bank"],table["defs"])
                assert transfer["sample"] == samples[rep] and transfer["steps"] == 200
                seconds[1] += transfer["elapsed"]
                steps[2] += transfer["steps"]
                x,y = images(root,TRANSFER,20,rep=rep)
                net = Mosaic(T=4,hier=True,route="learned",seed=seed,library=table,
                    map_seed=[seed_for("map","cifar",k,seed,rep) for k in TRANSFER])
                assert transfer["start"] == digest(net.head,net.bias,net.addr_logits,net.route_logits)
                for j,k in enumerate(TRANSFER):
                    row = net.export(j)
                    row.update(transfer["maps"][j])
                    assert reference.paths(row)["fully_live"]
                    pred = reference.infer(row,np.concatenate((q[j],x[j]))).argmax(-1)
                    fp32 = np.asarray(transfer["pred"][j])
                    assert int((fp32==yq[j].numpy()).sum()) == transfer["correct"][j]
                    support = int((pred[500:]==y[j].numpy()).sum())
                    if not np.array_equal(fp32,pred[:500]) or support!=transfer["support"][j]:
                        mismatches.append(dict(method=name,seed=seed,rep=rep,task=k,
                            query=np.flatnonzero(fp32!=pred[:500]).tolist(),
                            support_delta=support-transfer["support"][j]))
                    assert len(np.unique(row["indices"])) == transfer["live"][j]
                    for m in metrics:
                        scores[name][m][j,s,rep] = transfer[m][j]
    assert steps.tolist()==[34560,1728,19200]
    methods = {}
    for name,a in scores.items():
        a["correct"] /= 5
        methods[name] = dict(query=interval(a["correct"]),support=float(a["support"].mean()),
            live=float(a["live"].mean()),live_min=int(a["live"].min()),source=journal[name])
    order = ("reset_query","reset_support","persistent","rms")
    contrasts = {f"{a}-{b}":interval(scores[a]["correct"]-scores[b]["correct"],family=6)
                 for a,b in combinations(order,2)}
    return dict(steps=steps.tolist(),seconds=seconds.tolist(),mismatches=mismatches,
                methods=methods,contrasts=contrasts)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root")
    p.add_argument("--out",type=Path,default=Path("docs/mosaic3/episodes"))
    args = p.parse_args()
    torch.set_num_threads(1)
    (args.out/"summary.json").write_text(json.dumps(check(args.root,args.out),indent=2,
                                                    allow_nan=False)+"\n")

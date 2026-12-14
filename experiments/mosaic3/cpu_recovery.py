"""Verify the exact CPU launch order either side of the second worker interruption."""
import argparse
import json
from pathlib import Path

import torch

from episodes import digest,load
from episode_val import frozen,init,schedule,eval_batch
from model import Mosaic
from probe import seed_for
from rate_val import table

TASKS = (12,13,14,15)
METHODS = ("persistent","reset_support","reset_query","rms","rms_rows")
VALUES = (0.,.01,.1,1.)


def expected(group):
    if group=="rate":
        for seed in range(200,205):
            for method in ("ff","fl","hf","hl"):
                for rep in range(3):
                    for i,w in enumerate(VALUES):
                        yield f"rate-{method}-{seed}-{rep}-{i}.json.gz",(seed,method,rep,w)
    else:
        for kind in ("trained","fixed"):
            for seed in range(610,620):
                for method in METHODS:
                    if kind=="trained" and method in METHODS[:3]:
                        yield f"source-{seed}-{method}.json.gz",(seed,method,None,None)
                    for rep in range(5):
                        yield f"{kind}-{seed}-{method}-{rep}.json.gz",(seed,method,rep,kind)


def check(root,libraries,base,group):
    logs = base/"cpu-recovery"
    files = base/(group+"-val")
    plan = dict(expected(group))
    starts = {}
    config = set()
    keys = []
    summary = {}
    query = eval_batch(root,None)[3]
    for phase in ("before","after"):
        progress = (logs/f"{group}-{phase}.txt").read_text().splitlines()
        steps = 0
        wall = 0.
        for line in progress:
            name,seconds = line.split()
            keys.append(name)
            seed,method,rep,kind = plan[name]
            row = load(files/name)
            assert round(row["elapsed"],3)==float(seconds)
            wall += row["elapsed"]
            assert (row["seed"],row["method"])==(seed,method)
            config.add(row["torch"] if "torch" in row else "not_recorded_for_transfer")
            if rep is None:
                assert row["steps_map"]==1440 and row["steps_library"]==72
                init_table = init(seed,0,0).library()
                assert row["init"]==digest(init_table["bank"],init_table["defs"])
                assert row["ids"]==schedule(root,seed)[3]
                steps += 1512
                continue
            assert (row["rep"],row["steps"],row["query"])==(rep,200,query)
            assert row["ids"]==eval_batch(root,rep)[3]
            seeds = [seed_for("map","cifar",k,seed,rep) for k in TASKS]
            if group=="rate":
                lib,sha = table(libraries,method,seed)
                assert row["weight"]==kind and row["library"]==sha
                net = Mosaic(T=4,L=8,M=8,seed=seed,map_seed=seeds,library=lib,hier=method[0]=="h",
                             route="fixed" if method[1]=="f" else "learned")
                assert row["start"]==digest(net.addr_logits,net.route_logits,net.head,net.bias)
            else:
                lib = frozen(files,seed,method)
                assert row["library"]==digest(lib["bank"],lib["defs"])
                assert row["head"]==(kind=="trained")
                net = Mosaic(T=4,seed=seed,map_seed=seeds,library=lib,hier=True,route="learned",
                             head=row["head"])
                assert row["start"]==digest(net.addr_logits,net.route_logits)
                assert row["init_head"]==digest(net.head,net.bias)
            starts[name]=(row["start"],row["library"],row["ids"],row["query"])
            steps+=200
        summary[phase]=dict(cells=len(progress),steps=steps,training_seconds=wall)
    assert len(keys)==len(set(keys)) and keys==list(plan)
    assert set(keys)=={f.name for f in files.glob("*.json.gz")}
    restart = keys[summary["before"]["cells"]]
    reference = ("rate-fl-204-2-0.json.gz" if group=="rate" else
                 "fixed-611-rms_rows-3.json.gz")
    assert restart==("rate-fl-204-2-1.json.gz" if group=="rate" else "fixed-611-rms_rows-4.json.gz")
    if group=="episode":
        # Same rep and map seed, trained readout. Frozen matrix also checked against prior rep.
        old = load(files/reference)
        assert old["init_head"]==load(files/restart)["init_head"]
        reference = "trained-611-rms_rows-4.json.gz"
    assert starts[restart]==starts[reference]
    summary.update(verified=len(keys),duplicates=0,missing=0,unexpected=0,
                   restart=restart,prior_same_map_start=reference,
                   start_sha=starts[restart][0],library_sha=starts[restart][1],
                   interrupted_updates_bounds=[0,200],versions=sorted(config))
    return summary


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root")
    p.add_argument("libraries",type=Path)
    p.add_argument("--base",type=Path,default=Path("docs/mosaic3"))
    args = p.parse_args()
    torch.set_num_threads(1)
    report = {g:check(args.root,args.libraries,args.base,g) for g in ("rate","episode")}
    (args.base/"cpu-recovery"/"summary.json").write_text(json.dumps(report,indent=2)+"\n")

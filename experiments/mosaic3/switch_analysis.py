"""Recompute switch outcomes from stored discrete addresses and CIFAR train images."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import torch

from probe import images, seed_for
from stats import interval
from switches import (METHODS, REPS, RULES, SEEDS, TASKS, Switches, digest, files, ids,
                      library, reference)


def check(root, source, out):
    checked_ids = {rep:ids(root,rep) for rep in REPS}
    metrics = ("correct","support","changed","far","one","two","three","coverage","live","error")
    cubes = {name:{metric:np.full((len(TASKS),len(SEEDS),len(REPS)),np.nan)
                   for metric in metrics} for name in METHODS}
    steps, sec, cost = 0, 0., {}
    q, yq = images(root, TASKS, split="val")
    assert yq.shape == (len(TASKS),500)
    for rep, seed, path in files(out):
        r = json.loads(gzip.decompress(path.read_bytes()))
        assert (r["rep"],r["seed"],r["ids"]) == (rep,seed,checked_ids[rep])
        lib = library(source,seed)
        assert digest(lib["bank"],lib["defs"]) == r["bank_sha"]
        x, y = images(root, TASKS, 20, rep=rep)
        assert y.shape == (len(TASKS),100)
        assert set(r["runs"]) == set(METHODS)
        for name, run in r["runs"].items():
            assert run["method"] == name and run["steps"] == 200
            steps += run["steps"]
            sec += run["elapsed"]
            init = Switches(name,[seed_for("map","cifar",k,seed,rep) for k in TASKS],lib)
            assert digest(init.addr_logits.detach(),init.head.detach(),init.bias.detach()) == run["init"]
            assert run["cost"] == init.cost()
            assert cost.setdefault(name,run["cost"]) == run["cost"]
            for j,item in enumerate(run["tasks"]):
                assert item["task"] == TASKS[j]
                row = init.export(j)
                model = item["model"]
                assert row["initial_routes"] == model["initial_routes"]
                row.update(model)
                bit = np.asarray(row["routes"])
                assert bit.shape == (4,64) and np.isin(bit,[0,1]).all()
                a,b = np.split(bit,2,axis=1)
                if init.rule == "permute":
                    assert np.array_equal(a,b)
                if init.rule == "duplicate":
                    assert np.array_equal(a,1-b)
                if init.route != "learned":
                    assert np.array_equal(bit,row["initial_routes"])
                z,fanout,live = reference(row,np.concatenate((q[j],x[j])))
                pred = z.argmax(-1)
                assert np.array_equal(pred[:500],item["pred"])
                one,two,three = np.bincount(fanout.flatten(),minlength=4)[1:]
                assert [one,two,three] == item["fanout"] and one == three
                observed = dict(correct=(pred[:500]==yq[j].numpy()).sum(),
                                support=(pred[500:]==y[j].numpy()).sum(),
                                changed=(bit!=row["initial_routes"]).sum(),far=bit.sum(),
                                live=live.sum())
                assert all(item[k] == v for k,v in observed.items())
                observed.update(one=one,two=two,three=three,coverage=256-one,error=item["error"])
                for k,v in observed.items():
                    cubes[name][k][j,SEEDS.index(seed),rep] = v
    assert steps == 33600
    methods = {}
    for name, a in cubes.items():
        assert np.all(a["live"]==320)
        a["correct"] /= 5
        m = dict(query=interval(a["correct"]),support=a["support"].mean(),
                 max_logit_error=a["error"].max(),min_live=int(a["live"].min()),
                 bits=cost[name],total_bits={n:cost[name]["shared_bits"]+n*cost[name]["map_bits"]
                                              for n in (1,16,100)})
        for k in ("changed","far","one","two","three","coverage"):
            m[k] = float(a[k].mean()*100/256)
        methods[name] = m
    contrasts = [(r+"_learned",r+"_random") for r in RULES] + [
        (r+"_learned","fixed") for r in RULES] + [
        ("permute_learned","duplicate_learned"),("permute_learned","independent_learned"),
        ("independent_learned","duplicate_learned"),("permute_random","duplicate_random")]
    delta = {f"{a}-{b}":interval(cubes[a]["correct"]-cubes[b]["correct"],family=10)
             for a,b in contrasts}
    return dict(steps=steps,elapsed=sec,query_verified=336000,support_verified=67200,
                methods=methods,delta=delta)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root")
    p.add_argument("--out",type=Path,default=Path("docs/mosaic3/switches"))
    p.add_argument("--source",type=Path,default=Path("docs/mosaic3/probe"))
    args = p.parse_args()
    torch.set_num_threads(1)
    record = check(args.root,args.source,args.out)
    (args.out/"summary.json").write_text(json.dumps(record,indent=2)+"\n")

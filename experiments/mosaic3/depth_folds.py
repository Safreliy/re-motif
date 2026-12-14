"""Additional, exploratory source-only fold controls. See depth-folds/PLAN.md."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import data
from depth import Deep
from depth_run import fit
from stats import interval


def groups(fold):
    assert fold in (0,1,2)
    held = tuple(range(fold*4,fold*4+4))
    return tuple(t for t in range(12) if t not in held),held


def check(root,fold):
    train,held = groups(fold)
    def hashes(tasks,split,shots=None,rep=0):
        return {hashlib.sha256(v.tobytes()).digest() for k in tasks
                for v in data.load(root,"cifar",k,split,shots,rep)[0]}
    src = hashes(train,"train")
    q = hashes(held,"val")
    for rep in range(3):
        support = hashes(held,"train",20,rep)
        if (src & q) or (src & support) or (support & q):
            raise ValueError((fold,rep,len(src&q),len(src&support),len(support&q)))


def changes(seed,lib):
    pairs = lib["pairs"].clone()
    pairs[:,1] = pairs[:,1].roll(1,0)
    defs = lib["defs"].clone()
    defs[:,1] = defs[:,1].roll(1,0)
    rms = Deep(3,False,seed,[0]).library()
    rms["bank"] *= lib["bank"].norm(dim=1,keepdim=True)/rms["bank"].norm(dim=1,keepdim=True)
    torch.testing.assert_close(rms["bank"].norm(dim=1),lib["bank"].norm(dim=1))
    return dict(l3=lib,rotate_l3=dict(lib,pairs=pairs),rotate_l2=dict(lib,defs=defs),rms=rms)


def compact(net,result):
    return dict(correct=result["correct"],elapsed=result["elapsed"],rep=result["rep"],
                steps=result["steps"],train=result["train"],error=result["error"])


def run(root,fold,seed):
    train,held = groups(fold)
    result = dict(fold=fold,seed=seed,train=train,held=held,source={},transfer={})
    for level in (1,2,3):
        net,src = fit(root,level,False,seed,tasks=train)
        lib = net.library()
        result["source"][f"l{level}"] = dict(compact(net,src),library={k:v.tolist() for k,v in lib.items()})
        controls = changes(seed,lib) if level==3 else {f"l{level}":lib}
        for key,table in controls.items():
            rows = []
            for rep in range(3):
                adapted,out = fit(root,level,False,seed,table,rep,tasks=held)
                assert all(torch.equal(v,table[k]) for k,v in adapted.library().items())
                rows.append(compact(adapted,out))
            result["transfer"][key] = rows
    return result


def summary(root):
    report = []
    for fold in range(3):
        cube = {}
        change = {"rotate_l3":[],"rotate_l2":[]}
        for i,seed in enumerate(range(130,138)):
            obj = json.loads((root/f"fold-{fold}-{seed}.json").read_text())
            assert obj["seed"]==seed and obj["fold"]==fold
            assert (tuple(obj["train"]),tuple(obj["held"])) == groups(fold)
            for group,key in (("rotate_l3","pairs"),("rotate_l2","defs")):
                second = np.array(obj["source"]["l3"]["library"][key])[:,1].reshape(-1,1 if key=="pairs" else 2)
                change[group].append(float((second != np.roll(second,1,axis=0)).any(1).mean()))
            for k,rows in obj["transfer"].items():
                assert len(rows)==3 and [r["rep"] for r in rows]==[0,1,2]
                assert all(r["steps"]==200 and r["error"]<1.e-5 for r in rows)
                cube.setdefault(k,np.full((4,8,3),np.nan))[:,i] = np.array([r["correct"] for r in rows]).T/5
        report.append(dict(fold=fold,acc={k:float(a.mean()) for k,a in cube.items()},change=change,
                           contrasts={k:interval(cube["l3"]-a,family=15) for k,a in cube.items() if k!="l3"}))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root")
    parser.add_argument("out",type=Path)
    parser.add_argument("--folds",type=int,nargs="+",default=[0,1,2])
    parser.add_argument("--seeds",type=int,nargs="+",default=list(range(130,138)))
    parser.add_argument("--summary",action="store_true")
    args = parser.parse_args()
    if args.summary:
        print(json.dumps(summary(args.out),indent=2))
        return
    torch.set_num_threads(1)
    args.out.mkdir(parents=True,exist_ok=True)
    for fold in args.folds:
        check(args.root,fold)
        print(fold,"0 collisions",flush=True)
        for seed in args.seeds:
            dst = args.out/f"fold-{fold}-{seed}.json"
            if dst.exists():
                raise FileExistsError(dst)
            row = run(args.root,fold,seed)
            tmp = dst.with_suffix(".tmp")
            tmp.write_text(json.dumps(row,separators=(",",":"))+"\n")
            tmp.replace(dst)
            print(fold,seed,{k:round(sum(sum(r["correct"]) for r in v)/60,2)
                             for k,v in row["transfer"].items()},flush=True)


if __name__=="__main__":
    main()

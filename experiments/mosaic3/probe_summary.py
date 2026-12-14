"""Recount exploratory source-only probes without torch or input images."""
import argparse
import json
from pathlib import Path

import numpy as np

from stats import interval


def read(path):
    return json.loads(path.read_text())


def dynamics(root):
    result = {}
    for method in ("ff","fl","hf","hl"):
        docs = [read(root/f"base-{method}-{s}.json") for s in range(100,103)]
        traces = [d["adapt"]["trace"] for d in docs]
        assert all(d["source"]["tasks"] == list(range(8)) for d in docs)
        assert all(d["adapt"]["tasks"] == list(range(8,12)) for d in docs)
        rows = {}
        for trial in zip(*traces):
            row = {}
            for key, n in (("acc",500), ("train",100)):
                counts = np.rint(np.array([r[key] for r in trial])*n)
                row[key] = float(counts.mean()*100/n)
            if method.startswith("h"):
                row.update(entropy=float(np.mean([a["entropy"] for r in trial for a in r["macro"]])),
                           min_live=min(a["types"] for r in trial for a in r["macro"]),
                           min_unique=min(r["unique"] for r in trial))
            rows[trial[0]["step"]] = row
        result[method] = rows
    return result


def rotation(root):
    result = {}
    for method in ("hf", "hl"):
        docs = [read(root/f"rotate-{method}-{seed}.json") for seed in range(110,118)]
        x = np.empty((2,4,8,3))
        for i,d in enumerate(docs):
            assert d["seed"] == 110+i and d["method"] == method
            defs = d["definitions"]
            old, new = (np.array(defs[k]) for k in ("old","rotated"))
            assert old.shape == new.shape == (32,2,2)
            assert np.array_equal(old[:,0],new[:,0])
            assert np.array_equal(np.roll(old[:,1],1,axis=0),new[:,1])
            assert defs["unique_before"] == len(np.unique(old,axis=0))
            assert defs["unique_after"] == len(np.unique(new,axis=0))
            assert defs["changed"] == (old != new).any(axis=(1,2)).mean()
            assert [r["rep"] for r in d["pairs"]] == [0,1,2]
            for j,row in enumerate(d["pairs"]):
                assert row["original"]["init"] == row["rotated"]["init"]
                for n,k in enumerate(("original","rotated")):
                    assert row[k]["steps"] == 200
                    counts = np.array(row[k]["correct"])
                    assert counts.shape == (4,) and np.all((counts >= 0) & (counts <= 500))
                    x[n,:,i,j] = counts/5
        result[method] = dict(original=x[0].mean().item(), rotated=x[1].mean().item(),
                              loss_pp=interval(x[0]-x[1], family=2),
                              **{k:[r["definitions"][k] for r in docs]
                                 for k in ("changed","unique_before","unique_after")})
    return result


def depth(root):
    result, cubes = {}, {}
    for mixed in (0,1):
        for level in (1,2,3):
            name = f"L{level}" + ("-mixed" if mixed else "")
            docs = [read(root/f"depth-{level}-{mixed}-{s}.json") for s in range(120,125)]
            all_reps = [r for d in docs for r in d["transfer"]]
            for i,d in enumerate(docs):
                assert d["seed"] == i+120 and d["level"] == level and d["mixed"] == mixed
                assert d["source"]["steps"] == 1000
                assert [r["rep"] for r in d["transfer"]] == [0,1,2]
                assert d["bits"] == docs[0]["bits"]
                shared = 256+1024+(512+32*mixed)*(level>=2)+640*(level==3)
                per_task = 40+32*65*5+2*128+128*(32+2*mixed,10,6)[level-1]
                for n in (1,16,100):
                    assert d["bits"]["total"][str(n)] == shared+n*per_task
            for r in all_reps:
                assert len(r["correct"]) == 4 and r["steps"] == 200 and r["error"] < 1.e-5
                assert all(0<=v<=500 for v in r["correct"])
                assert abs(np.mean(r["mac"]) - (2368-1024*r["narrow"])) < 1.e-5
                for stage,n in (("l2",1024),("l3",512)):
                    if r[stage] is not None:
                        counts = np.array(r[stage]["counts"])
                        assert counts.sum() == n and (counts>0).sum() == r[stage]["types"]
            cube = np.array([[r["correct"] for r in d["transfer"]] for d in docs]).transpose(2,0,1)/5
            cubes[name] = cube
            row = dict(acc=float(cube.mean()), train=float(np.mean([r["train"] for r in all_reps])*100),
                       narrow=float(np.mean([r["narrow"] for r in all_reps])),
                       mac=float(np.mean([r["mac"] for r in all_reps])),
                       bits=docs[0]["bits"], max_error=max(r["error"] for r in all_reps))
            for stage in ("l2","l3"):
                if all_reps[0][stage] is not None:
                    row[stage] = {k:float(np.mean([r[stage][k] for r in all_reps]))
                                  for k in ("types","entropy","repeated","across_tasks",
                                            "across_layers","by_task")}
            result[name] = row
    pairs = [("L3","L2"),("L3","L1"),("L3-mixed","L2-mixed"),
             ("L3-mixed","L1-mixed")]+[(f"L{k}-mixed",f"L{k}") for k in (1,2,3)]
    result["contrasts"] = {f"{a} vs {b}": interval(cubes[a]-cubes[b],family=len(pairs))
                           for a,b in pairs}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--depth",type=Path)
    args = parser.parse_args()
    print(json.dumps(dict(dynamics=dynamics(args.root),rotation=rotation(args.root),
                          depth=depth(args.depth) if args.depth else None),indent=2))

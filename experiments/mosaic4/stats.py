"""Recompute top-1 and paired multiway bootstrap from class-major raw records."""
import argparse
from collections import defaultdict
import csv
from functools import lru_cache
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np

from audit import manifest, require, ROOT, MANIFEST_SHA

KEY = ("method","task","k","seed","support")
PRIMARY = ("free_grow","free_static")
DAG = ("dag_grow","dag_static")
REPS = 20000


def records(paths):
    for path in paths:
        for file in sorted(path.rglob("*.json*")) if path.is_dir() else [path]:
            if path.is_dir() and file.name == "prefix.json":  # GPU run metadata, not an episode
                continue
            if file.suffix == ".jsonl":
                yield from (json.loads(line) for line in file.read_text().splitlines() if line.strip())
            elif file.suffix == ".json":
                obj = json.loads(file.read_text())
                yield from (obj if isinstance(obj, list) else [obj])
            else:
                raise ValueError(f"Unknown file {file}")


def key(row):
    return tuple(row[k] for k in KEY)


def cost_table(path):
    result = {}
    libraries = {}
    if path:
        with path.open(encoding="utf-8-sig",newline="") as f:
            for row in csv.DictReader(f):
                for field in (*KEY[2:],"shared_bytes","task_bytes"):
                    row[field] = int(row[field])
                require(key(row) not in result and row["shared_bytes"]>=0 and row["task_bytes"]>0, "Cost row")
                for extra in ("shared_raw","task_raw","mac","live_mac","n","correct","disagree","reference_correct"):
                    if row.get(extra) not in (None,""):
                        row[extra] = int(row[extra])
                if row["method"] in (*PRIMARY,*DAG) and "shared_sha" in row:
                    uid = row["method"],row["seed"]
                    identity = (row["shared_sha"],row["shared_bytes"])
                    require(len(identity[0])==64 and identity[1]>0, f"Missing library {uid}")
                    require(libraries.setdefault(uid,identity)==identity, f"Changed frozen library {uid}")
                result[key(row)] = row
    return result


def check(row, plan, split, test, candidate_budget=32):
    m,t,k,s,r = key(row)
    require(type(m)==str and bool(m) and all(type(i)==int and i>=0 for i in (s,r,k)), f"Key {key(row)}")
    task = plan["tasks"][t]
    partition = "target" if split=="test" else split
    require(row["split"]==split and task["split"]==partition, f"Split {key(row)}")
    ids = test[t] if split=="test" else task["hold"]
    if k==0:
        require(t=="c10all" and split=="test" and sum(map(len, task["fit"]))==49999, "Full support")
    else:
        require(all(len(pool)>=k for pool in task["support"][str(r)]), f"Invalid support {key(row)}")
    nclass = len(task["classes"])
    if "winner" in row.get("log",{}):
        log = row["log"]
        expected = nclass*(k-k*4//5) if k else sum(len(p)-len(p)*4//5 for p in task["fit"])
        require(log["n"]==expected, f"Inner validation {key(row)}")
        scores = log["correct"]
        require(all(type(x)==int and 0<=x<=expected for x in scores), f"Candidate count {key(row)}")
        require(log["winner"]==scores.index(max(scores)), f"Map selection {key(row)}")
        if m in (*PRIMARY,*DAG,"discrete_grow","discrete_static"):
            require(len(scores)==candidate_budget, f"Candidate budget {key(row)}")
            require(log["discrete"]==m.startswith("discrete_"), f"Readout {key(row)}")
    require(len(ids)==nclass and min(map(len,ids))>0, f"Class count {key(row)}")
    y = np.repeat(np.arange(nclass),list(map(len,ids)))
    raw = row["pred"]
    require(len(raw)==len(y)==row["n"], f"Length {key(row)}")
    require(all(type(p)==int and 0<=p<nclass for p in raw), f"Prediction {key(row)}")
    correct = int(np.count_nonzero(y==raw))
    require(correct==row["correct"], f"Incorrect raw count {key(row)}")
    return correct*100./len(y)


@lru_cache(maxsize=32)
def weights(shape):
    # In each draw take Cartesian products of resampled tasks, seeds, supports.
    rng = np.random.Generator(np.random.PCG64(4004))
    w = np.ones((REPS,1),dtype=np.int32)
    for size in shape:
        indices = rng.integers(size,size=(REPS,size))
        counts = np.eye(size,dtype=np.int32)[indices].sum(1,dtype=np.int32)
        w = (w[:,:,None]*counts[:,None,:]).reshape(REPS,-1)
    return w


def describe(points):
    axes = [sorted(set(keys)) for keys in zip(*points)]
    shape = tuple(map(len,axes))
    result = dict(n=len(points),axes=axes,mean=float(np.mean(list(points.values()))),
                  lo=None,hi=None,lo_adj=None,hi_adj=None,rectangular=False)
    if len(points) != int(np.prod(shape)):
        return result
    result["rectangular"] = True
    if len(points)>1:
        values = np.array([points[cell] for cell in product(*axes)])
        samples = np.einsum("ij,j->i",weights(shape),values)/len(points)
        q = np.quantile(samples,[.025,.975,.0125,.9875])
        result.update(zip(("lo","hi","lo_adj","hi_adj"),map(float,q)))
    return result


def bits(cells, costs, m, k):
    keys = [(m,t,k,s,r) for t,s,r in cells]
    priced = [costs[x] for x in keys if x in costs]
    if len(priced)!=len(keys):
        return dict(priced=len(priced))
    def totals(suffix):
        shared = 8*sum(x["shared_"+suffix] for x in priced)/len(priced)
        task = 8*sum(x["task_"+suffix] for x in priced)/len(priced)
        return dict(shared=shared,task=task,**{f"n{i}":shared/i+task for i in [1,16,100]})
    result = dict(priced=len(priced),**totals("bytes"))
    if all(type(x.get("shared_raw"))==type(x.get("task_raw"))==int for x in priced):
        result["raw"] = totals("raw")
    for field in ("mac","live_mac"):
        if all(type(x.get(field))==int for x in priced):
            result[field] = sum(x[field] for x in priced)/len(priced)
    if all(type(x.get("disagree"))==int for x in priced):
        result["disagree"] = sum(x["disagree"] for x in priced)
    return result


def contrasts(methods):
    if "free_grow" in methods:
        for b in sorted(methods-{"free_grow"}):
            yield "free_grow",b
    for a,b in [DAG,("fixed_grow","fixed_static"),("free_static","fixed_static"),
                ("discrete_grow","discrete_static"),("free_static","random")]:
        if {a,b}<=methods:
            yield a,b


def factorial(methods):
    names = ("free_grow","free_static","fixed_grow","fixed_static")
    if not all(name in methods for name in names):
        return None
    cells = sorted(set.intersection(*(set(methods[m]) for m in names)))
    if not cells:
        return None
    effects = defaultdict(dict)
    for cell in cells:
        a,b,c,d = [methods[m][cell] for m in names]
        effects["growth"][cell] = ((a-b)+(c-d))/2
        effects["wiring"][cell] = ((a-c)+(b-d))/2
        effects["interaction"][cell] = (a-b)-(c-d)
    return {effect:describe(points) for effect,points in effects.items()}


def summarize(rows,plan,split,test=None,costs=None):
    if costs is None:
        costs = {}
    runs = defaultdict(lambda:defaultdict(dict))
    tasks = defaultdict(list)
    fingerprints = {}
    total = 0
    for row in rows:
        acc = check(row,plan,split,test)
        m,t,k,s,r = key(row)
        if key(row) in costs:
            entry = costs[key(row)]
            if "n" in entry:
                require(entry["n"]==row["n"], f"Replay length {key(row)}")
            if "correct" in entry:
                mismatch = entry.get("disagree",0)
                require(0<=mismatch<=row["n"] and 0<=entry["correct"]<=row["n"], f"Replay range {key(row)}")
                ref = entry.get("reference_correct")
                if ref is not None and ref!="":
                    require(ref==row["correct"], f"GPU count {key(row)}")
                require(abs(entry["correct"]-row["correct"])<=mismatch, f"Replay count {key(row)}")
        require(key(row) not in fingerprints, f"Duplicate {key(row)}")
        fingerprints[key(row)] = sha256(bytes(row["pred"])).hexdigest()
        total += row["n"]
        ds = plan["tasks"][t]["dataset"]
        runs[ds,k][m][t,s,r] = acc
        tasks[t,k,m].append(acc)
    require(fingerprints, "No runs")
    predictions_sha = sha256(json.dumps(sorted(fingerprints.items())).encode()).hexdigest()
    summary = dict(manifest=MANIFEST_SHA,split=split,records=len(fingerprints),predictions=total,
                   predictions_sha=predictions_sha,reps=REPS,methods=[],tasks=[],pairs=[])
    for (t,k,m),values in sorted(tasks.items()):
        summary["tasks"].append(dict(task=t,k=k,method=m,n=len(values),mean=float(np.mean(values))))
    for (ds,k),methods in sorted(runs.items()):
        design = factorial(methods)
        if design:
            summary.setdefault("factorial",[]).append(dict(dataset=ds,k=k,**design))
        for m,points in sorted(methods.items()):
            summary["methods"].append(dict(dataset=ds,k=k,method=m,bits=bits(points,costs,m,k),**describe(points)))
        for a,b in contrasts(set(methods)):
            # Deterministic baselines have no library seed. Pair each seed with
            # the same recorded baseline, preserving one observation per (t,r).
            paired_b = methods[b]
            matched_cost = costs
            broadcast = b in ("linear_q4","head_only") and {s for _,s,_ in paired_b}=={0}
            if broadcast:
                paired_b = dict(paired_b)
                matched_cost = dict(costs)
                for t,s,r in methods[a]:
                    if (t,0,r) in methods[b]:
                        paired_b[t,s,r] = methods[b][t,0,r]
                    if (b,t,k,0,r) in costs:
                        matched_cost[b,t,k,s,r] = costs[b,t,k,0,r]
            common = sorted(methods[a].keys() & paired_b.keys())
            if not common:
                continue
            points = {c:methods[a][c]-paired_b[c] for c in common}
            left,right = [bits(common,matched_cost,m,k) for m in (a,b)]
            result = dict(dataset=ds,k=k,a=a,b=b,**describe(points),
                          a_unmatched=len(methods[a])-len(common),b_unmatched=len(paired_b)-len(common),
                          deterministic_b=broadcast)
            if "n16" in left and "n16" in right:
                result["exact_replay"] = left.get("disagree")==right.get("disagree")==0
                result["ratio"] = {n:left[n]/right[n] for n in ("n1","n16","n100")}
            if split=="test" and (a,b)==PRIMARY and ds=="c100" and k==100:
                expected = set(product([f"c{i}" for i in range(12,20)],range(5),range(3)))
                result["planned_grid"] = expected==set(points)
                if result["planned_grid"] and "ratio" in result:
                    ratio = result["ratio"]["n16"]
                    result["accuracy_threshold"] = bool(result["mean"]>=2 and result["lo_adj"]>0 and ratio<=1.10)
                    result["cost_threshold"] = bool(result["lo_adj"]>-1 and ratio<=.75)
            summary["pairs"].append(result)
    return summary


def test_indices(path,plan):
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    require(sha256(raw).hexdigest()=="20346045392ef322f8596d20171270aa29cdd4dee1f817f7f8646c3d87bdb086",
            "Unexpected test manifest")
    data = json.loads(raw)
    expected = {name for name,t in plan["tasks"].items() if t["split"]=="target"}
    require(set(data)==expected, "Wrong target tasks")
    seen = {"c10":set(),"c100":set()}
    for name,rows in data.items():
        ds = plan["tasks"][name]["dataset"]
        require(len(rows)==len(plan["tasks"][name]["classes"]), "Incorrect test classes")
        for row in rows:
            require(len(row)==(1000 if ds=="c10" else 100) and row==sorted(row), "Incorrect test order")
            for i in row:
                require(type(i)==int and 0<=i<10000 and i not in seen[ds], "Duplicate or invalid test ID")
                seen[ds].add(i)
    require(len(seen["c10"])==10000 and len(seen["c100"])==4000,"Test count")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs",nargs="+",type=Path,help="Run JSON, JSONL, or directories with only run files")
    parser.add_argument("--split",choices=("validation","test","source"),default="validation")
    parser.add_argument("--costs",type=Path)
    parser.add_argument("--manifest",type=Path,default=ROOT/"manifest.json")
    parser.add_argument("--test",type=Path,default=ROOT/"test.json")
    args = parser.parse_args()
    plan = manifest(args.manifest)
    test = test_indices(args.test,plan) if args.split=="test" else None
    out = summarize(records(args.inputs),plan,args.split,test,cost_table(args.costs))
    print(json.dumps(out,indent=2,allow_nan=False))


if __name__=="__main__":
    main()

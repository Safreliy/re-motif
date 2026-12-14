"""Check frozen target grids, original labels, library addresses and paired predictions."""
import argparse
from collections import defaultdict
from hashlib import sha256
import io
from itertools import product
import json
from pathlib import Path
import tarfile

import numpy as np

from audit import require, ROOT, manifest
from stats import PRIMARY, DAG, check, describe, key, records, test_indices

PAIRS = (*PRIMARY,*DAG)
FLAT = ("head_only","linear_q4","cnn","cnn_aug")
METHODS = (*PAIRS,"random","fixed_grow","fixed_static","discrete_grow","discrete_static",
           "iii","untrained","damage","free_weights",*FLAT)


def reference(archives,plan,test):
    """Independent record-based join. No call to the index exporter."""
    classes = {}
    for path,ds in zip(archives,("c100","c10"),strict=True):
        blob = path.read_bytes()
        require(sha256(blob).hexdigest()==plan["sha256"][ds],"Archive SHA")
        with tarfile.open(fileobj=io.BytesIO(blob)) as z:
            names = [n for n in z.getnames() if "test" in n and n.endswith(".bin")]
            require(len(names)==1,"Test member")
            x = np.frombuffer(z.extractfile(names[0]).read(),dtype=np.uint8).reshape(10000,-1)
        for t,indices in test.items():
            task = plan["tasks"][t]
            if task["dataset"]!=ds:
                continue
            ids = np.asarray(indices).ravel()
            if ds=="c100":
                require(set(np.flatnonzero(x[:,0]==int(t[1:])))==set(ids),f"Coarse labels {t}")
            else:
                require(set(ids)==set(range(10000)),f"Images {t}")
            labels = x[ids,-3073]
            y = np.array([task["classes"].index(v) for v in labels])
            require(np.array_equal(y,np.repeat(np.arange(len(indices)),len(indices[0]))),f"Fine labels {t}")
            classes[t] = y
    return classes


def settings(row,plan,source):
    m,t,k,s,r = key(row)
    task = plan["tasks"][t]
    expected = [k]*len(task["classes"]) if k else list(map(len,task["fit"]))
    require(row["log"]["counts"]==expected, f"Support size {key(row)}")
    if m in FLAT:
        require("source" not in row and "adapt" not in row,"Control leakage")
        return
    require(row["adapt"]==dict(candidates=32,pack=8,batch=256,reg=.1), f"Search configuration {key(row)}")
    require(len(row["log"]["correct"])==32 and row["log"]["discrete"]==m.startswith("discrete_"),"Map search")
    mode = "dag" if m in DAG else "spatial_fixed" if m.startswith("fixed_") else "iii" if m=="iii" else "spatial"
    require(row["mode"]==mode,f"Graph mode {key(row)}")
    if m=="untrained":
        require("source" not in row,"Untrained source")
    else:
        expected_source = source["h01" if m in DAG else "f01"]["artifacts"][row["source"]]
        grow = not m.endswith("_static") and m!="iii"
        require(expected_source["seed"]==s and expected_source["grow"]==grow, f"Library {key(row)}")


def paired(predictions,y,tasks,k,methods,seeds=range(5)):
    a,b = methods
    points = {}
    totals = defaultdict(int)
    for t,s,r in product(tasks,seeds,range(3) if k else [0]):
        l = predictions[a,t,k,s,r]
        h = predictions[b,t,k,s,r]
        good_l,good_h = l==y[t],h==y[t]
        gain = int((good_l&~good_h).sum())
        loss = int((~good_l&good_h).sum())
        totals["gain"] += gain
        totals["loss"] += loss
        totals["different"] += int((l!=h).sum())
        totals["predictions_per_arm"] += len(l)
        points[t,s,r] = (gain-loss)*100/len(l)
    d = describe(points)
    means = {name:{v:float(np.mean([value for cell,value in points.items() if cell[i]==v]))
                  for v in d["axes"][i]} for i,name in enumerate(["task","seed","support"])}
    signs = [int(np.count_nonzero(np.sign(list(points.values()))==i)) for i in (1,0,-1)]
    return dict(a=a,b=b,k=k,domain="c10" if len(tasks)==1 else "c100",**d,
                margins=means,totals=totals,win_tie_loss=signs)


def verify(inputs,archives,k_values,only_pairs):
    plan = manifest(ROOT/"manifest.json")
    test = test_indices(ROOT/"test.json",plan)
    source = json.loads((ROOT/"validation_source.json").read_text())
    y = reference(archives,plan,test)
    target = PAIRS if only_pairs else METHODS
    expected = {(m,t,k,s,r) for k in k_values for m,t,s,r in product(target,
                 list(test) if k in (5,20,100) else ["c10all"],range(5),range(3) if k else [0])}
    got = {}
    for row in records(inputs):
        ident = key(row)
        m,t,k,s,r = ident
        require(ident in expected and ident not in got,f"Unexpected or duplicate {ident}")
        settings(row,plan,source)
        check(row,plan,"test",test)
        pred = np.asarray(row["pred"],dtype=np.uint8)
        require(int((pred==y[t]).sum())==row["correct"],f"Direct recount {ident}")
        got[ident] = pred
    require(got.keys()==expected, f"Missing {len(expected-got.keys())} observations")
    by_domain = [["c10all"],[f"c{i}" for i in range(12,20)]]
    pairs = [paired(got,y,domain,k,arms) for k in k_values for arms in (PRIMARY,DAG)
             for domain in by_domain if k in (5,20,100) or len(domain)==1]
    output = dict(records=len(got),predictions=sum(map(len,got.values())),pairs=pairs)
    if not only_pairs:
        same = {}
        for m in ("head_only","linear_q4"):
            control = {(t,k,r) for method,t,k,s,r in got if method==m}
            changed = sum(not np.array_equal(got[m,t,k,0,r],got[m,t,k,s,r])
                          for t,k,r in control for s in range(1,5))
            same[m] = dict(comparisons=len(control)*4,different=changed)
        output["deterministic"] = same
    return output


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archives",nargs=2,type=Path,required=True)
    p.add_argument("--pairs",action="store_true")
    p.add_argument("--k",type=int,action="append",required=True)
    p.add_argument("inputs",nargs="+",type=Path)
    a = p.parse_args()
    print(json.dumps(verify(a.inputs,a.archives,a.k,a.pairs),indent=2))

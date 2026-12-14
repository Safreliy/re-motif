"""Descriptive definition counts. No query data, labels or outcomes used."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path

import numpy as np


def effective(lib):
    # Two scalar paths meeting at a private tanh vertex may be permuted if
    # their incoming and outgoing wires move together. Odd symmetry of tanh
    # also permits changing all signs on both sides of a hidden vertex.
    bank = np.array(lib["bank"])
    width = np.array(lib.get("width",[1]*len(lib["defs"])))+1
    signatures = []
    for (a,b),n in zip(bank[np.array(lib["defs"])],width):
        paths = {}
        for j in range(n):
            incoming = tuple(a[j])
            sign = 1 if incoming < tuple(-a[j]) else -1
            key = tuple(sign*a[j])
            paths[key] = paths.get(key,0.) + sign*b[:,j]
        signatures.append(tuple(sorted((k,tuple(v)) for k,v in paths.items() if v.any())))
    return signatures,width


def row(doc,rep):
    lib = doc["library"]
    signatures,width = effective(lib)
    ids = np.asarray(doc["transfer"][rep]["model"]["indices"])
    l2 = np.array(lib["pairs"])[ids] if doc["level"]==3 else ids
    active_width = np.array([len(s) for s in signatures])[l2]
    if doc["level"]==3:
        signatures = [(signatures[i],signatures[j]) for i,j in lib["pairs"]]
    seen = {signatures[k] for k in np.unique(ids)}
    active = Counter(signatures[k] for k in ids.ravel())
    tasks = [{signatures[k] for k in np.unique(batch)} for batch in ids]
    layers = [{signatures[k] for k in np.unique(batch)} for batch in ids.swapaxes(0,1)]
    return dict(id_types=len(np.unique(ids)),unique_defs=len(set(signatures)),live=len(seen),
                width_redundant=float((active_width < width[l2]).mean()),
                repeated=sum(n>1 for n in active.values()),
                shared_all_tasks=len(set.intersection(*tasks)),
                shared_blocks=len(set.intersection(*layers)))


def example(doc):
    assert doc["level"]==3 and doc["seed"]==200
    lib = doc["library"]
    _,width = effective(lib)
    model = doc["transfer"][0]["model"]
    ids = np.asarray(model["indices"])
    k = int(np.bincount(ids.ravel()).argmax())
    parts = []
    for m in lib["pairs"][k]:
        n = int(width[m])
        a,b = lib["defs"][m]
        bank = np.array(lib["bank"])
        parts.append(dict(l2=m,width=n,rows=[a[:n],b],A=bank[a[:n]].tolist(),B=bank[b,:n].tolist()))
    uses = []
    for t,l,i in np.argwhere(ids==k).tolist():
        r = model["routes"][t][l][i]
        d = l+1
        s = [d,3-d,17,33][r]
        uses.append(dict(task=t+16,block=l,position=i,route=r,src=[i,(i+s)%64],dst=[i,(i+d)%64]))
    return dict(l3=k,parts=parts,placements=uses)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models",type=Path)
    args = parser.parse_args()
    report = {}
    for l in (2,3):
        for m in (0,1):
            docs = [json.loads(gzip.decompress((args.models/f"cpu-{l}-{m}-{seed}.json.gz").read_bytes()))
                    for seed in range(200,205)]
            rows = [row(doc,r) for doc in docs for r in range(3)]
            key = f"L{l}"+("-mixed" if m else "")
            report[key] = {k:float(np.mean([r[k] for r in rows])) for k in rows[0]}
            if l==3:
                report[key]["example"] = example(docs[0])
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()

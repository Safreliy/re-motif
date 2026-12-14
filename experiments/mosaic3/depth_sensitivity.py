"""Check exact ID hashes and the impact of removing train coincidences for CPU maps."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

import data
from stats import interval


def audit(root):
    def hashes(x):
        return [hashlib.sha256(v.tobytes()).digest() for v in x]

    support, query = {}, {}
    src = [data.idhash(data.ids_for(root,"cifar",k)) for k in range(12)]
    all_train = set(hashes(data.raw(root,"cifar")[0]))
    for task in range(16,20):
        x,y,ids = data.load(root,"cifar",task,"test")
        test_hashes = hashes(x)
        query[task] = dict(labels=y,ids=ids,checksum=data.idhash(ids),
                           nonduplicate=np.array([v not in all_train for v in test_hashes]))
        for rep in range(3):
            pixels,_,selected = data.load(root,"cifar",task,"train",20,rep)
            seen = set(hashes(pixels))
            support[task,rep] = dict(checksum=data.idhash(selected),
                                    nonduplicate=np.array([v not in seen for v in test_hashes]))
    return src,query,support


def score(doc,src,query,support):
    assert doc["source"]["train_hash"]==src
    out = np.empty((3,4,3))
    for rep,r in enumerate(doc["transfer"]):
        assert rep==r["rep"]
        for j,task in enumerate(range(16,20)):
            test = query[task]
            subset = support[task,rep]
            assert test["checksum"]==r["query_hash"][j]
            assert subset["checksum"]==r["train_hash"][j]
            correct = test["labels"]==np.asarray(r["model"]["pred"][j])
            assert int(correct.sum())==r["correct"][j]
            out[:,j,rep] = [correct.mean(),correct[subset["nonduplicate"]].mean(),
                            correct[test["nonduplicate"]].mean()]
    return 100*out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root")
    parser.add_argument("models",type=Path)
    parser.add_argument("--freeze",required=True)
    args = parser.parse_args()
    docs = [json.loads(gzip.decompress(p.read_bytes())) for p in sorted(args.models.glob("cpu-*.json.gz"))]
    assert len(docs)==30 and all(d["freeze"]==args.freeze for d in docs)
    src,q,s = audit(args.root)
    cube = {}
    for d in docs:
        key = f'L{d["level"]}'+("-mixed" if d["mixed"] else "")
        a = cube.setdefault(key,np.full((3,4,5,3),np.nan))
        a[:,:,d["seed"]-200] = score(d,src,q,s)
    report = dict(test_train={k:v["ids"][~v["nonduplicate"]].tolist() for k,v in q.items()},
                  test_support={f"{k}-{rep}":q[k]["ids"][~v["nonduplicate"]].tolist()
                                for (k,rep),v in s.items()})
    for i,name in enumerate(("original","drop_support","drop_train")):
        values = {k:v[i] for k,v in cube.items()}
        assert len(values)==6 and all(np.isfinite(v).all() for v in values.values())
        report[name] = dict(mean={k:float(v.mean()) for k,v in values.items()},
                            l3_l1=interval(values["L3"]-values["L1"],family=7))
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()

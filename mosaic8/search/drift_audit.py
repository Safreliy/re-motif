"""Rescore paired FiQA development perturbations. One or more seeds, no selection."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import tarfile

import numpy as np

from mosaic8.search.compare import validate,paired
from mosaic8.search.evaluate import read
from mosaic8.search.index import sha


def collect(path,queries):
    with tarfile.open(path) as t:
        for item in t:
            if not item.isfile() or not item.name.endswith("/drift.json"):
                continue
            folder = item.name[:-len("drift.json")]
            meta = json.load(t.extractfile(item))
            if meta["code_sha256"]!=sha(Path(__file__).with_name("drift.py")):
                raise ValueError("unexpected code")
            arrays = {}
            for name,r in meta["runs"].items():
                raw = t.extractfile(folder+name+".jsonl").read()
                if sha256(raw).hexdigest()!=r["sha256"]:
                    raise ValueError("modified rankings")
                values = validate(list(map(json.loads,raw.splitlines())),queries)
                if not np.allclose(values.mean(0),[r["ndcg10"],r["recall50"]],atol=1e-10,rtol=0):
                    raise ValueError("unexpected aggregate")
                arrays[name] = values
            yield folder,meta,arrays


def audit(paths,queries,out,method=None):
    qs = read(queries)
    groups = [q["family"] for q in qs]
    records = sorted(r for path in paths for r in collect(path,qs)
                     if not method or Path(r[0]).name.startswith(method))
    if not records or len({r[1]["map_sha256"] for r in records})!=len(records):
        raise ValueError("expected unique map runs")
    if len({r[1]["runs"]["base"]["sha256"] for r in records})!=1:
        raise ValueError("baseline changed")
    means = {k:np.stack([r[2][k] for r in records]).mean(axis=0) for k in records[0][2]}
    labels = ["ndcg10","recall50"]
    raw = {k:dict(zip(labels,a.mean(axis=0).tolist())) for k,a in means.items()}
    contrasts = {}
    def add(label,diff):
        ci = paired(diff,groups)
        contrasts[label] = {k:dict(delta=float(diff[:,j].mean()),ci95=ci[j].tolist(),
                                       wins=int((diff[:,j]>1e-12).sum()),losses=int((diff[:,j]<-1e-12).sum()))
                            for j,k in enumerate(labels)}
    for b,a in [("query_only","base"),("doc_only","base"),("both","base"),
                ("both","query_only"),("mean_only","query_only"),("mean_removed","both"),
                ("mean_removed","query_only"),("half","query_only")]:
        add(b+" - "+a,means[b]-means[a])
    add("interaction",means["both"]-means["query_only"]-means["doc_only"]+means["base"])
    result = dict(source_sha256=[sha(p) for p in paths],queries_sha256=sha(queries),
                  runs={k:m for k,m,_ in records},mean=raw,contrasts=contrasts,draws=10000,seed=808)
    out.write_bytes((json.dumps(result,indent=2)+"\n").encode())
    for k,v in contrasts.items():
        print(k,v["ndcg10"])


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("paths",type=Path,nargs="+")
    p.add_argument("--queries",type=Path,default=Path("data/fiqa/dev.jsonl"))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--method",choices=["axes","lora"])
    audit(**vars(p.parse_args()))

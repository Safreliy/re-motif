"""Paired uncertainty and inspectable examples from saved top-50 rankings."""
import argparse
import json
from pathlib import Path

import numpy as np

from mosaic8.search.evaluate import metrics,read
from mosaic8.search.index import sha


def paired(delta, families, draws=10000, seed=808):
    names = sorted(set(families))
    by_name = {name:i for i,name in enumerate(names)}
    inverse = np.asarray([by_name[k] for k in families])
    counts = np.bincount(inverse)
    sums = np.zeros((len(names),2))
    np.add.at(sums,inverse,delta)
    generator = np.random.default_rng(seed)
    samples = []
    for j in range(0,draws,250):
        chosen = generator.integers(len(names),size=(min(250,draws-j),len(names)))
        samples.append(sums[chosen].sum(axis=1)/counts[chosen].sum(axis=1)[:,None])
    return np.quantile(np.concatenate(samples),[.025,.975],axis=0).T


def validate(ranks,queries):
    if len(ranks)!=len(queries):
        raise ValueError("different query counts")
    values = []
    for r,q in zip(ranks,queries):
        if r["id"]!=q["id"] or len(r["ranked"])!=50 or len(set(r["ranked"]))!=50:
            raise ValueError("invalid query order or incomplete top 50")
        m = metrics(r["ranked"],q["pos"])
        if any(abs(r[k]-v)>1e-8 for k,v in m.items()):
            raise ValueError(f"inconsistent judgment for {q['id']}")
        values.append([m["ndcg10"],m["recall50"]])
    return np.asarray(values)


def inspect(queries,base,candidate,examples=2):
    a = np.stack([validate(r,queries) for r in base])
    b = np.stack([validate(r,queries) for r in candidate])
    def summarize(mask):
        x,y = a[:,mask],b[:,mask]
        families = [q["family"] for q,take in zip(queries,mask) if take]
        diff = y.mean(0)-x.mean(0)
        ci = paired(diff,families)
        summary = dict(n=len(families),families=len(set(families)))
        for j,k in enumerate(("ndcg10","recall50")):
            summary[k] = dict(base=float(x[:,:,j].mean()),candidate=float(y[:,:,j].mean()),
                base_seeds=x[:,:,j].mean(1).tolist(),candidate_seeds=y[:,:,j].mean(1).tolist(),
                delta=float(diff[:,j].mean()),ci95=ci[j].tolist(),
                wins=int((diff[:,j]>1e-12).sum()),losses=int((diff[:,j]<-1e-12).sum()))
        return summary
    result = dict(all=summarize(np.ones(len(queries),dtype=bool)))
    for lang in sorted(set(q["lang"] for q in queries)):
        if len({q["lang"] for q in queries})>1:
            result[lang] = summarize(np.array([q["lang"]==lang for q in queries]))

    def render(i):
        q = queries[i]
        def describe(runs):
            return [dict(top=run[i]["ranked"][0],top_score=run[i]["scores"][0],
                         positive_ranks={p:j for j,p in enumerate(run[i]["ranked"],1) if p in q["pos"]})
                    for run in runs]
        return dict(id=q["id"],query=q["text"],lang=q["lang"],pos=q["pos"],family=q["family"],
                    delta_ndcg10=float(delta[i]),base=describe(base),candidate=describe(candidate))
    delta = b[:,:,0].mean(0)-a[:,:,0].mean(0)
    result["wins"] = [render(i) for i in np.argsort(-delta,kind="stable") if delta[i]>1e-12][:examples]
    result["losses"] = [render(i) for i in np.argsort(delta,kind="stable") if delta[i]<-1e-12][:examples]
    return result


def compare(queries,base,candidate,out):
    summary = inspect(read(queries),list(map(read,base)),list(map(read,candidate)))
    summary.update(queries_sha256=sha(queries),base_sha256=[sha(p) for p in base],
                   candidate_sha256=[sha(p) for p in candidate],draws=10000,seed=808)
    out.parent.mkdir(exist_ok=True,parents=True)
    out.write_bytes((json.dumps(summary,ensure_ascii=False,indent=2)+"\n").encode())
    print(out,summary["all"])
    return summary


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queries",type=Path,required=True)
    parser.add_argument("--base",type=Path,nargs="+",required=True)
    parser.add_argument("--candidate",type=Path,nargs="+",required=True)
    parser.add_argument("--out",type=Path,required=True)
    compare(**vars(parser.parse_args()))

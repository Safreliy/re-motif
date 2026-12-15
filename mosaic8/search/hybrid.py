"""Exploratory weighted reciprocal rank fusion of two top-50 page lists."""
import argparse
import json
from pathlib import Path

from mosaic8.data.prepare import write
from mosaic8.search.evaluate import read, metrics


def fuse(dense, lexical, weight, k):
    if weight < 0 or k < 0:
        raise ValueError("negative fusion parameter")
    scores = {p:1/(k+i) for i,p in enumerate(dense["ranked"][:50],1)}
    for i,(p,s) in enumerate(zip(lexical["ranked"][:50],lexical["scores"][:50],strict=True),1):
        if s > 0 and weight > 0:
            scores[p] = scores.get(p,0.) + weight/(k+i)
    pages = sorted(scores,key=lambda p:-scores[p])[:50]
    return dict(ranked=pages,scores=[scores[p] for p in pages])


def run(dense, lexical, queries, weight, k, out=None):
    results = []
    for a,b,q in zip(dense,lexical,queries,strict=True):
        if a["id"]!=b["id"] or b["id"]!=q["id"]:
            raise ValueError("query mismatch")
        r = dict(id=q["id"],family=q["family"],lang=q["lang"],**fuse(a,b,weight,k))
        if q.get("pos"):
            r.update(metrics(r["ranked"],q["pos"]))
        results.append(r)
    if out:
        write(Path(out),results)
    result = dict(k=k,weight=weight,n=len(results))
    for lang in [None]+sorted(set(r["lang"] for r in results)):
        pool = [r for r in results if not lang or lang==r["lang"]]
        result[lang or "all"] = {
            name:sum(r[name] for r in pool)/len(pool)
            for name in ["ndcg10","recall50"] if name in pool[0]}
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dense")
    p.add_argument("lexical")
    p.add_argument("queries")
    p.add_argument("out")
    p.add_argument("--weight",type=float,required=True)
    p.add_argument("--k",type=float,required=True)
    args = p.parse_args()
    print(json.dumps(run(read(args.dense),read(args.lexical),read(args.queries),args.weight,args.k,args.out)))

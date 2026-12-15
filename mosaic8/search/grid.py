"""Dev-only grid. Persist all trials, choose by nDCG then recall then lower weight."""
from pathlib import Path
import argparse
import json
from mosaic8.search.hybrid import run
from mosaic8.search.evaluate import read
from mosaic8.search.index import sha


def grid(data,baseline,out):
    out.mkdir(parents=True,exist_ok=True)
    result={}
    for domain in ("pg","fiqa"):
        paths=[baseline/(domain+"_dev.jsonl"),out/("bm25_"+domain+"_dev.jsonl"),data/domain/"dev.jsonl"]
        a,b,q=map(read,paths)
        trials=[run(a,b,q,w,k) for w in (0,.05,.1,.2,.4,.6,.8,1.) for k in (1,5,10,20,60) if w or k==1]
        best=max(trials,key=lambda x:(x["all"]["ndcg10"],x["all"]["recall50"],-x["weight"],-x["k"]))
        print(domain,best)
        run(a,b,q,best["weight"],best["k"],out/("hybrid_"+domain+"_dev.jsonl"))
        result[domain]=dict(inputs={p.name:sha(p) for p in paths},best=best,trials=trials)
    (out/"hybrid_grid.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=Path("data"))
    p.add_argument("--baseline",type=Path,default=Path("mosaic8/results"))
    p.add_argument("--out",type=Path,default=Path("mosaic8/search/results"))
    grid(**vars(p.parse_args()))

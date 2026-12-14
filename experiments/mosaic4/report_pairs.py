"""Trace each matched prediction change to its hard model and labelled query."""
from statistics import mean
import numpy as np


def grid(raw, spec, queries, sensitivity):
    series=[]
    for group in sensitivity["original"]:
        a,b=group["a"],group["b"]
        ds,k=group["domain"],group["k"]
        cells=[]
        gain,loss,different,n=0,0,0,0
        for task in group["axes"][0]:
            assert spec[task]["dataset"]==ds
            target=np.repeat(np.arange(len(queries[task])),list(map(len,queries[task])))
            for seed in group["axes"][1]:
                for support in group["axes"][2]:
                    pair=[raw[(m,task,k,seed,support)] for m in (a,b)]
                    x,y=(np.asarray(r["pred"]) for r in pair)
                    assert len(x)==len(y)==len(target)
                    nx,ny=(int((v==target).sum()) for v in (x,y))
                    assert (nx,ny)==tuple(r["correct"] for r in pair)
                    good=int(((x==target)&(y!=target)).sum())
                    bad=int(((y==target)&(x!=target)).sum())
                    changed=int((x!=y).sum())
                    assert nx-ny==good-bad and changed>=good+bad
                    cells.append(dict(task=task,seed=seed,support=support,n=len(target),
                       x=nx,y=ny,gain=good,loss=bad,different=changed))
                    gain+=good
                    loss+=bad
                    different+=changed
                    n+=len(target)
        assert group["totals"]==dict(gain=gain,loss=loss,different=different,predictions_per_arm=n)
        for axis,buckets in group["margins"].items():
            for key,expected in buckets.items():
                observed=mean((r["x"]-r["y"])*100/r["n"] for r in cells if str(r[axis])==key)
                assert abs(observed-expected)<1e-9
        series.append(dict(dataset=ds,k=k,method=a,cells=cells))
    assert len(series)==8 and sum(len(g["cells"]) for g in series)==540
    return sorted(series,key=lambda g:(g["dataset"]!="c100",-g["k"],g["method"]!="free_grow"))


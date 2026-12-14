"""Independent CPU readout of all train-only flat-patch controls (no graph)."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
import data


def features(images):
    # First tile the image into 8x8-pixel regions. Average the four copies of
    # every within-patch coordinate, then combine regions by quadrant.
    x=(images.astype(np.float64)-127.5)/127.5
    region=x.reshape(-1,3,4,2,4,4,2,4).mean((3,6))
    full=region.transpose(0,2,4,1,3,5).reshape(-1,4,4,48)
    groups=full.reshape(-1,2,2,2,2,48).swapaxes(2,3).reshape(-1,4,4,48)
    base=groups.mean(2)
    # Walsh signs from the parity of the intersecting row and column bits.
    basis=(np.arange(4)[:,None]+np.arange(48))%4
    signs=np.stack([1-2*((basis&j==1)|(basis&j==2)).astype(int) for j in range(4)],axis=1)
    projected=(groups*signs).sum(2)/2
    return {"base":base.reshape(len(x),192),"full":full.reshape(len(x),768),
            "projected":projected.reshape(len(x),192)}


def infer(f,n):
    mu=f[:n].mean(0)
    norm=np.maximum(f[:n].std(0),.001)
    z=(f-mu)/norm
    x=z[:n]
    y=np.eye(5).repeat(n//5,axis=0)
    # Equivalent dual ridge system with unpenalized offset.
    alpha=np.linalg.solve(x@x.T+np.eye(n)*(.1*n),y)
    score=z[n:]@(x.T@alpha)+y.mean(0)
    assert np.isfinite(score).all()
    return score


def run(plan,raw,c100):
    assert sha256(plan.read_bytes()).hexdigest()=="10a8b0a4b9b903611171f795f8f57410747a434e5735b7f7c3e0118a6790398c"
    tasks=json.loads(plan.read_text())["tasks"]
    train=data.read(c100,"c100")[0]["train"]
    counts={}
    mismatches=[]
    seen=set()
    labels=np.arange(5).repeat(240)
    for row in map(json.loads,raw.open()):
        assert row["method"]=="flat_patch" and row["split"]=="source_fold" and row["seed"] is None
        task,k,r=row["task"],row["k"],row["support"]
        assert (task,k,r) not in seen
        seen.add((task,k,r))
        spec=tasks[task]
        idx=np.concatenate(spec["support"][str(k)][str(r)]+spec["query"])
        assert len(idx)==len(set(idx))==5*k+1200
        for name,f in features(train[idx]).items():
            ref=row["pool"][name]
            assert ref["head_bits"]==(f.shape[1]+1)*160 and ref["pool_bits"]==2
            scores=infer(f,5*k)
            y=scores.argmax(1)
            gpu=np.array(ref["pred"])
            assert (gpu==labels).sum()==ref["hits"]
            counts.setdefault(name,Counter()).update(n=len(y),gpu_correct=ref["hits"],
                 cpu_correct=int((y==labels).sum()),diff=int((y!=gpu).sum()))
            for j in np.flatnonzero(y!=gpu):
                mismatches.append(dict(task=task,k=k,support=r,readout=name,query=int(j),
                   cpu=int(y[j]),gpu=int(gpu[j]),gap=float(scores[j,y[j]]-scores[j,gpu[j]])))
    assert len(seen)==60
    return {"totals":counts,"mismatches":mismatches}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan",type=Path,default=Path("docs/mosaic4/source_fold.json"))
    p.add_argument("--raw",type=Path,default=Path("docs/mosaic4/raw/zb0.jsonl"))
    p.add_argument("--c100",type=Path,default=Path("/tmp/mosaic3_data_7f7a2ea/cifar-100-binary.tar.gz"))
    args=p.parse_args()
    print(json.dumps(run(args.plan,args.raw,args.c100),indent=2,sort_keys=True))

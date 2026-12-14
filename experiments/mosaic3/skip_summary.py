"""Scalar path-length counting and independent hard predictions for delayed links."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import torch

from probe import images
from stats import interval
from switches import SEEDS,REPS,TASKS,digest,ids,library


def second(l,r,skip):
    d = 1 << (l%4)
    offsets = np.array([d,2 if d==1 else 1,17,33])
    src = (np.arange(64)+offsets[r])%64
    delay = np.minimum(l,np.array([0,0,1,2])[r]) if skip else np.zeros(64,int)
    return l-delay,src


def reference(row,table,x,skip):
    weights = table[np.array(row["indices"])]
    history = [np.asarray(x,dtype=np.float64).T]
    for l,(r,uv) in enumerate(zip(row["routes"],weights)):
        t,j = second(l,np.asarray(r),skip)
        a = history[l]
        b = np.stack(history)[t,j]
        z = np.tanh(uv[:,0,:,0,None]*a[:,None]+uv[:,0,:,1,None]*b[:,None])
        v = np.einsum("woi,win->won",uv[:,1],z)
        history.append(np.tanh((v[:,0]+np.roll(v[:,1],1<<(l%4),axis=0))/np.sqrt(2)))
    return history[-1].T @ row["head"] + row["bias"]


def paths(row,table,skip):
    # x[target,input,n] counts active paths using exactly n visited blocks.
    x = np.zeros((64,64,5),dtype=np.int64)
    x[:,:,0] = np.eye(64,dtype=np.int64)
    history = [x]
    weights = table[np.array(row["indices"])]
    delay = []
    for l,(r,uv) in enumerate(zip(row["routes"],weights)):
        t,j = second(l,np.asarray(r),skip)
        delay.extend((l-t).tolist())
        ports = np.stack([history[l],np.stack(history)[t,j]],axis=1)
        z = np.einsum("woi,winp->wonp",uv[:,0]!=0,ports)
        y = np.einsum("woi,winp->wonp",uv[:,1]!=0,z)
        joined = y[:,0] + np.roll(y[:,1],1<<(l%4),axis=0)
        assert not np.any(joined[:,:,-1])
        history.append(np.roll(joined,1,axis=-1))
    output = np.einsum("wc,wnp->cnp",np.array(row["head"])!=0,history[-1])
    histogram = output.sum((0,1))
    assert np.all(output.sum(2)>0)
    if not skip:
        assert np.count_nonzero(histogram)==1 and histogram[-1]>0
    lens = np.arange(1,10,2)
    return dict(counts=histogram.tolist(),delays=np.bincount(delay,minlength=3).tolist(),
        length=float((lens@histogram)/histogram.sum()),shortest=int(lens[histogram>0].min()),
        longest=int(lens[histogram>0].max()),reachable=int((output.sum(2)>0).sum()))


def audit(root,out,source):
    samples = [ids(root,rep) for rep in REPS]
    q,labels = images(root,TASKS,split="val")
    fields = ("query","support","flip","length","shortest","longest","skip1","skip2","changed")
    cubes = {k:{m:np.full((4,8,3),np.nan) for m in fields} for k in "ABCD"}
    times = {k:0. for k in cubes}
    memory = {}
    path_rows = []
    errors = []
    steps = 0
    for s,seed in enumerate(SEEDS):
        lib = library(source,seed)
        table = lib["bank"].numpy().astype(np.float64)[lib["defs"].numpy()]
        for rep in REPS:
            x,y = images(root,TASKS,20,rep=rep)
            pack = json.loads(gzip.decompress((out/f"skip-{seed}-{rep}.json.gz").read_bytes()))
            assert pack["samples"]==samples[rep]
            assert pack["bank"]==digest(lib["bank"],lib["defs"])
            runs = pack["runs"]
            assert set(runs)==set(cubes) and len({v["start"] for v in runs.values()})==1
            for cell,rv in runs.items():
                skipped = cell in ("C","D")
                assert (cell,seed,rep,200)==(rv["cell"],rv["seed"],rv["rep"],rv["steps"])
                assert memory.setdefault(cell,rv["decoded_bytes"])==rv["decoded_bytes"]
                times[cell] += rv["elapsed"]
                steps += rv["steps"]
                for j,k in enumerate(TASKS):
                    row = rv["maps"][j]
                    routes = np.array(row["routes"])
                    initial = np.array(row["initial_routes"])
                    if cell in ("A","C"):
                        assert np.array_equal(routes,initial)
                    stats = paths(row,table,skipped)
                    path_rows.append(dict(seed=seed,task=k,rep=rep,cell=cell,**stats))
                    all_x = np.concatenate((q[j],x[j]))
                    primary = reference(row,table,all_x,skipped).argmax(-1)
                    flip = reference(row,table,q[j],not skipped).argmax(-1)
                    for key,pred,target,total in [
                            ("pred",primary[:500],labels[j],"correct"),
                            ("support_pred",primary[500:],y[j],"support"),
                            ("flipped_pred",flip,labels[j],"flipped")]:
                        expected = np.array(rv[key][j])
                        assert int((expected==target.numpy()).sum())==rv[total][j]
                        for ix in np.flatnonzero(pred!=expected):
                            errors.append([cell,seed,rep,k,key,int(ix),int(expected[ix]),int(pred[ix])])
                    values = dict(query=rv["correct"][j]/5,support=rv["support"][j],
                        flip=rv["flipped"][j]/5,changed=100*(routes!=initial).mean(),
                        skip1=100*stats["delays"][1]/256,skip2=100*stats["delays"][2]/256,
                        **{n:stats[n] for n in ("length","shortest","longest")})
                    for name,v in values.items():
                        cubes[cell][name][j,s,rep] = v
    assert steps==19200
    a,b,c,d = [cubes[key]["query"] for key in "ABCD"]
    contrasts = {"B-A":b-a,"D-C":d-c,"C-A":c-a,"D-B":d-b,"interaction":d-c-b+a}
    for key,v in cubes.items():
        contrasts[key+"-flip"] = v["query"]-v["flip"]
    return dict(steps=steps,times=times,decoded_bytes=memory,errors=errors,
                methods={k:{n:interval(v) for n,v in a.items()} for k,a in cubes.items()},
                delta={k:interval(v,family=9) for k,v in contrasts.items()}),path_rows


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root")
    p.add_argument("--source",type=Path,default=Path("docs/mosaic3/probe"))
    p.add_argument("--out",type=Path,default=Path("docs/mosaic3/skip"))
    args = p.parse_args()
    torch.set_num_threads(1)
    result,records = audit(args.root,args.out,args.source)
    (args.out/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    (args.out/"paths.json.gz").write_bytes(gzip.compress(json.dumps(records).encode(),mtime=0))

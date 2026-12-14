"""Independent NumPy replay of L3 maps without torch, optimizer or model.py."""
from pathlib import Path
import argparse
import gzip
import json

import numpy as np

if __package__:
    from . import data
else:
    import data


def decode(doc,model):
    level = doc["level"]
    lib = doc["library"]
    ids = np.asarray(model["indices"])
    assert ids.dtype.kind in "iu"
    assert ids.shape == (4,2,64)+[(2,2,2),(2,),()][level-1]
    assert ids.min()>=0 and ids.max()<(16,32,64)[level-1]
    if level == 3:
        pairs = np.asarray(lib["pairs"])
        assert pairs.shape==(64,2) and pairs.min()>=0 and pairs.max()<32
        ids = pairs[ids]
    width = np.ones((4,2,64,2),dtype=int)
    if doc["mixed"]:
        width = np.asarray(lib["width"])[ids] if level>=2 else np.asarray(model["width"])
    assert width.shape==(4,2,64,2) and np.isin(width,[0,1]).all()
    if level>=2:
        refs = np.asarray(lib["defs"])
        assert refs.shape==(32,2,2) and refs.min()>=0 and refs.max()<16
        ids = refs[ids]
    bank = np.asarray(lib["bank"],dtype=np.float64)
    assert bank.shape==(16,2) and np.isfinite(bank).all()
    return bank[ids],width+1


def predict(doc,model,x):
    x = np.asarray(x,dtype=np.float64)
    assert x.shape[0]==4 and x.shape[2]==64
    weights,width = decode(doc,model)
    routes = np.asarray(model["routes"])
    assert routes.shape==(4,2,64) and routes.min()>=0 and routes.max()<4
    for l in range(2):
        d = l+1
        s = np.array([d,3-d,17,33])[routes[:,l]]
        second = (np.arange(64)+s)%64
        z = np.stack([x,np.take_along_axis(x,second[:,None,:],axis=2)],-1)
        for j in range(2):
            first = weights[:,l,:,j,0]
            second = weights[:,l,:,j,1]
            h = np.tanh(z[...,0,None]*first[:,None,:,:,0]+z[...,1,None]*first[:,None,:,:,1])
            h[...,1] *= (width[:,None,l,:,j]==2)
            z = h[...,0,None]*second[:,None,:,:,0]+h[...,1,None]*second[:,None,:,:,1]
            if j==0:
                z = np.tanh(z)
        x = np.tanh((z[...,0]+np.roll(z[...,1],d,axis=2))/np.sqrt(2.))
    return x@np.asarray(model["head"])+np.asarray(model["bias"])[:,None,:]


def verify(doc,x,y):
    results = []
    for row in doc["transfer"]:
        model = row["model"]
        out = predict(doc,model,x)
        assert np.isfinite(out).all()
        pred = out.argmax(2)
        reported = np.asarray(model["pred"])
        assert np.array_equal((reported==y).sum(1),row["correct"])
        for i,cm in enumerate(model["cm"]):
            assert np.array_equal(np.bincount(y[i]*5+reported[i],minlength=25).reshape(5,5),cm)
        sorted_out = np.sort(out,axis=-1)
        margins = sorted_out[...,-1]-sorted_out[...,-2]
        results.append(dict(rep=row["rep"],mismatches=int((pred!=reported).sum()),
                    largest_margin=float(margins[pred!=reported].max(initial=0.)),
                    net_correct=int((pred==y).sum()-(reported==y).sum())))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root")
    parser.add_argument("models",type=Path)
    parser.add_argument("--freeze",required=True)
    args = parser.parse_args()
    docs = [json.loads(gzip.decompress(p.read_bytes())) for p in sorted(args.models.glob("cpu-*.json.gz"))]
    if len(docs)!=30 or any(d["freeze"]!=args.freeze for d in docs):
        raise ValueError("Expected all frozen CPU maps.")
    expected = {(k,m,s) for k in (1,2,3) for m in (False,True) for s in range(200,205)}
    assert {(d["level"],d["mixed"],d["seed"]) for d in docs}==expected
    images,labels,ids = zip(*(data.load(args.root,"cifar",k,"test") for k in range(16,20)))
    x = np.stack(images).astype(np.float32).mean(2)/np.float32(127.5)-1
    x = x.reshape(4,500,8,4,8,4).mean((3,5)).reshape(4,500,64)
    y = np.stack(labels)
    all_rows = []
    for d in docs:
        assert all([data.idhash(v) for v in ids]==r["query_hash"] for r in d["transfer"])
        for r in verify(d,x,y):
            all_rows.append(dict(level=d["level"],mixed=d["mixed"],seed=d["seed"],**r))
    print(json.dumps(dict(predictions=len(all_rows)*2000,mismatches=sum(r["mismatches"] for r in all_rows),
                          exceptions=[r for r in all_rows if r["mismatches"]]),indent=2))


if __name__=="__main__":
    main()

"""Validation-only signal decomposition, planned after t100. CPU FP64."""
from pathlib import Path
import argparse
import json
import numpy as np
import data
import export
import export_graph
from stats import describe

VARIANTS=("original","after","residual","mean_input","head_only")


def evaluate(trace,w,x,linear=False):
    values=list(x.reshape(-1,48).T.copy())
    for row in trace["rows"]:
        coeff=w[row["addr"]]
        z=np.full_like(values[0],coeff[-1])
        for i,j in enumerate(row["inputs"]):
            z+=coeff[i]*values[j]
        if not linear:
            if row["act"]!="relu":
                raise ValueError("Expected source ReLU library")
            np.maximum(z,0,out=z)
        values.append(z)
    return np.stack([values[j] for j in trace["outputs"]],axis=1).reshape(x.shape)


def components(trace,w,raw):
    x=(raw.astype(np.float64)-127.5)/127.5
    p=x.reshape(len(x),3,2,4,4,2,4,4).transpose(0,2,5,3,6,1,4,7).reshape(len(x),4,16,48)
    m=p.mean(axis=2)
    f=evaluate(trace,w,p).mean(axis=2)
    g=evaluate(trace,w,m)
    residual=f-g
    flat=x.reshape(len(x),3,8,4,8,4).mean(axis=(3,5))
    return np.stack([u.reshape(len(x),192) for u in (f,g,residual,m,flat)]),p


def fit(f,y):
    fit=f[:len(y)]
    center=fit.mean(0)
    z=f-center
    std=np.sqrt(np.maximum((z[:len(y)]**2).mean(0),1e-6))
    z=z/std
    train=z[:len(y)]
    t=np.eye(5)[y]
    coeff=np.linalg.solve(train.T@train+.1*len(y)*np.eye(192),train.T@t)
    return (z[len(y):]@coeff+t.mean(0)).argmax(1)


def measure(model,raw,y,labels):
    w=model["w"].astype("f8")
    trace=export_graph.expand(model["lib"],model["map"],w)
    chunks=[]
    for i in range(0,len(raw),96):
        pieces,p=components(trace,w,raw[i:i+96])
        chunks.append(pieces)
        if i==0:
            before=evaluate(trace,w,p,True).mean(2)
            after=evaluate(trace,w,p.mean(2),True)
            affine=float(np.max(np.abs(before-after)))
    f=np.concatenate(chunks,axis=1)
    err=float(np.max(np.abs(f[0]-f[1]-f[2])))
    recover=float(np.max(np.abs(f[0]-(f[1]+f[2]))))
    if max(affine,err,recover)>1e-10:
        raise ValueError("Algebraic test failed")
    scores=[fit(z,y) for z in f]
    rms=np.sqrt(np.mean(f[:3,len(y):]**2,axis=(1,2)))
    return dict(affine_error=affine,reconstruction_error=recover,
                rms=rms.tolist(),rms_fraction=float(rms[2]/rms[0]),
                pred=[p.tolist() for p in scores],correct=[int((p==labels).sum()) for p in scores])


def summarize(records):
    out={}
    for mode in ("spatial","dag"):
        rows=[r for r in records if r["family"]==mode]
        values={}
        for arm in ("free_grow","free_static"):
            cells=[r for r in rows if r["method"]==arm]
            for i,v in enumerate(VARIANTS):
                values[arm,v]={(r["task"],r["seed"],r["support"]):100*r["correct"][i]/r["n"] for r in cells}
                if len(values[arm,v])!=30:
                    raise ValueError("Incomplete validation grid")
        mode_result={}
        for task in ("c10","c11","both"):
            def select(a,v):
                return {k:x for k,x in values[a,v].items() if task=="both" or k[0]==task}
            def pair(a,v,b,u):
                x,y=select(a,v),select(b,u)
                return describe({k:x[k]-y[k] for k in x})
            mode_result[task]=[dict(variant=v,grow=describe(select("free_grow",v)),
                    static=describe(select("free_static",v)),
                    growth=pair("free_grow",v,"free_static",v),
                    grow_vs_original=pair("free_grow",v,"free_grow","original"),
                    static_vs_original=pair("free_static",v,"free_static","original")) for v in VARIANTS]
        out[mode]=mode_result
    amplitude=[]
    for mode in ("spatial","dag"):
        for task in ("c10","c11"):
            for arm in ("free_grow","free_static"):
                rows=[r for r in records if r["family"]==mode and r["task"]==task and r["method"]==arm]
                amplitude.append(dict(family=mode,method=arm,task=task,
                    rms=np.mean([r["rms"] for r in rows],axis=0).tolist(),
                    fraction=float(np.mean([r["rms_fraction"] for r in rows]))))
    return dict(families=out,amplitude=amplitude,affine_error=max(r["affine_error"] for r in records),
                reconstruction_error=max(r["reconstruction_error"] for r in records),
                mismatches=sum(r["refit_changes"] for r in records))


def main(args):
    tasks=json.loads(args.manifest.read_text())["tasks"]
    images=data.read(args.c100,"c100")[0]["train"]
    args.out.mkdir(parents=True,exist_ok=True)
    records=[]
    for mode,tag in (("spatial","f02"),("dag","h02")):
        folder=args.validation/tag
        refs={r["sha256"]:r for r in map(json.loads,(args.ledger/(tag+".jsonl")).open())}
        for row in map(json.loads,(folder/"replay.jsonl").open()):
            spec=tasks[row["task"]]
            if spec["split"]!="validation" or row["k"]!=100:
                raise ValueError("This script is restricted to K100 validation")
            groups=spec["support"][str(row["support"])]
            ids=np.concatenate([g[:100] for g in groups]+spec["hold"])
            y=np.repeat(np.arange(5),100)
            labels=np.repeat(np.arange(5),list(map(len,spec["hold"])))
            model=export.decode(*export.read_pair(folder,row["paths"]))
            measured=measure(model,images[ids],y,labels)
            ref=refs[row["checkpoint_sha256"]]
            measured.update({k:row[k] for k in ("method","task","seed","support","n","task_sha")})
            measured.update(family=mode,
                    refit_changes=int((np.asarray(ref["pred"])!=measured["pred"][0]).sum()))
            records.append(measured)
            if len(records)%20==0:
                print(len(records),flush=True)
    (args.out/"records.jsonl").write_text("".join(json.dumps(r,separators=(",",":"))+"\n" for r in records))
    (args.out/"summary.json").write_text(json.dumps(summarize(records),indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest",type=Path,default=Path("docs/mosaic4/manifest.json"))
    p.add_argument("--ledger",type=Path,default=Path("docs/mosaic4/raw"))
    p.add_argument("--validation",type=Path,default=Path("docs/mosaic4/report-validation"))
    p.add_argument("--c100",type=Path,default=Path("/tmp/mosaic3_data_7f7a2ea/cifar-100-binary.tar.gz"))
    p.add_argument("--out",type=Path,required=True)
    main(p.parse_args())

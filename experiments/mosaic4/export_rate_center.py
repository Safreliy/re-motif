"""Post-t100 exploratory correction. See docs/mosaic4/report-rate-center-plan.md."""
import argparse
from pathlib import Path
import json
import numpy as np
import codec
import data
import export
import export_rate as rate
from export_rate_eval import CAPS, METHODS, features, summarize


def corrected(task, mean, original, bits):
    if bits==32:
        return task
    obj=codec.unpack(task,numpy=True)
    h=obj["head"].astype("f4") if bits==16 else rate.dequantize(obj["qhead"])
    bias=original[-1]+mean@(original[:-1]-h[:-1])
    if bits==16:
        obj["head"][-1]=bias
    else:
        obj["qhead"]["bias"]=bias.astype("f4")
    return codec.pack(obj)


def choose(shared,task,mean,head,budgets):
    out={}
    for bits,base in rate.versions(task):
        result=corrected(base,mean,head,bits)
        for cap in budgets:
            if cap not in out and len(shared)+16*len(result)<=cap*16:
                out[cap]=bits,base,result
    return out


def map_bytes(raw):
    """Marginal compressed bytes with other fields held fixed."""
    obj=codec.unpack(raw)
    if "map" not in obj:
        return 0
    del obj["map"]
    return len(raw)-len(codec.pack(obj))


def group(rows):
    out=summarize(rows)
    for g in out["methods"]:
        cells=[p for p in rows if p["dataset"]==g["dataset"] and p["cap"]==g["cap"]
               and p["method"]==g["method"] and p["bits"] is not None]
        if cells:
            for field in ("bits","map_bytes","map_fraction","same_width_acc","rms_before","rms_after"):
                g[field+"_avg"]=float(np.mean([p[field] for p in cells]))
            g["switched"]=sum(p["shift"] for p in cells)
    out["split"]="test"
    return out


def main(args):
    out=args.output
    out.mkdir(exist_ok=False,parents=True)
    tasks=json.loads((args.docs/"manifest.json").read_text())["tasks"]
    test=json.loads((args.docs/"test.json").read_text())
    arrays={}
    rows=[]
    key=lambda x:(x["method"],x["task"],x["seed"],x["support"],x["cap"])
    base={key(r):r for r in map(json.loads,(args.original/"records.jsonl").open())}
    for r in map(json.loads,(args.models/"replay.jsonl").open()):
        if r["method"] not in METHODS or r["k"]!=100:
            continue
        shared,task=export.read_pair(args.models,r["paths"])
        model=export.decode(shared,task)
        spec=tasks[r["task"]]
        name=spec["dataset"]
        if name not in arrays:
            arrays[name]=data.read(getattr(args,name),name)[0]
        ids=np.concatenate([group[:100] for group in spec["support"][str(r["support"])]])
        train=arrays[name]["train"][ids]
        m=features(model,train).mean(axis=0,dtype=np.float64)
        h=model["head"]
        chosen=choose(shared,task,m,h,CAPS[name])
        groups=test[r["task"]]
        f=features(model,arrays[name]["test"][np.concatenate(groups)])
        y=np.repeat(np.arange(len(groups)),list(map(len,groups)))
        for cap in CAPS[name]:
            row={k:r[k] for k in ("method","task","seed","support","n")}
            row.update(dataset=name,cap=cap,bits=None)
            old=base[key(row)]
            if cap in chosen:
                bits,unc,packed=chosen[cap]
                a=export.decode(shared,unc)["head"]
                b=export.decode(shared,packed)["head"]
                if bits!=32 and not np.array_equal(a[:-1],b[:-1]):
                    raise ValueError("Only bias may change")
                if bits==32 and packed!=task:
                    raise ValueError("FP32 must be identical")
                def rms(x):
                    return float(np.sqrt(np.mean((m@(x[:-1]-h[:-1])+x[-1]-h[-1])**2)))
                def predict(x):
                    return (f@x[:-1]+x[-1]).argmax(1)
                before=predict(a)
                after=predict(b)
                if bits==old["bits"] and export.sha(before.astype("u1").tobytes())!=old["pred_sha"]:
                    raise ValueError("Same-width reference changed")
                amount=map_bytes(packed)
                row.update(bits=bits,shift=bits!=old["bits"],bytes=len(shared)/16+len(packed),
                           same_width_acc=float(100*(before==y).mean()),
                           correct=int((after==y).sum()),pred_sha=export.sha(after.astype("u1").tobytes()),
                           task_sha=export.sha(packed),map_bytes=amount,map_fraction=amount/cap,
                           rms_before=rms(a),rms_after=rms(b))
                if row["bytes"]>cap:
                    raise ValueError("Budget exceeded")
                if r["seed"]==r["support"]==0 and r["task"] in ("c12","c10all"):
                    row["paths"]=export.save(out/"models",(shared,packed))
            rows.append(row)
        if len(rows)%300==0:
            print(len(rows),flush=True)
    if set(map(key,rows))!=set(base):
        raise ValueError("Original and corrected grids differ")
    (out/"records.jsonl").write_text("".join(json.dumps(x,separators=(",",":"))+"\n" for x in rows))
    (out/"summary.json").write_text(json.dumps(group(rows),indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("models",type=Path)
    p.add_argument("original",type=Path)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--docs",type=Path,default=Path("docs/mosaic4"))
    p.add_argument("--c100",type=Path,default=Path("/tmp/mosaic3_data_7f7a2ea/cifar-100-binary.tar.gz"))
    p.add_argument("--c10",type=Path,default=Path("/tmp/mosaic4_rgb/cifar-10-binary.tar.gz"))
    main(p.parse_args())

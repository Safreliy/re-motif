"""Evaluate paired, fixed per-task file limits (report-rate-plan.md)."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import json
import numpy as np
import data
import export
import export_graph
import export_rate
import replay
from stats import describe

CAPS = {"c100":(1024,1280,1536,2048,3072,5120),"c10":(1536,2048,3072,4096,6144,9216)}
METHODS = ("free_grow","free_static","random","head_only")


def features(model, rgb):
    x = replay.normalize(rgb)
    if model["kind"] == "head_only":
        return x.reshape(-1,3,8,4,8,4).mean((3,5)).reshape(-1,192)
    trace = export_graph.expand(model["lib"],model["map"],model["w"])
    return np.concatenate([replay.scalar(trace,model["w"],x[i:i+128])
                           for i in range(0,len(x),128)])


def summarize(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["dataset"],row["cap"],row["method"]].append(row)
    summary, scores = [], {}
    for (dataset,cap,method),points in sorted(grouped.items()):
        complete = [p for p in points if p["bits"]]
        info = dict(dataset=dataset,cap=cap,method=method,total=len(points),fits=len(complete))
        if complete:
            info["bytes"] = float(np.mean([p["bytes"] for p in complete]))
            info["widths"] = dict(Counter(p["bits"] for p in complete))
        if len(complete)==len(points):
            values = {(p["task"],p["seed"],p["support"]):100*p["correct"]/p["n"] for p in complete}
            if len(values) != len(points):
                raise ValueError("Duplicate cell")
            scores[dataset,cap,method] = values
            info["accuracy"] = describe(values)
        summary.append(info)
    pairs=[]
    for (dataset,cap,method),a in sorted(scores.items()):
        if method!="free_grow":
            continue
        for other in METHODS[1:]:
            b = scores.get((dataset,cap,other))
            if not b:
                continue
            if other == "head_only":
                b = {(t,s,r):b[t,0,r] for t,s,r in a if (t,0,r) in b}
            if set(a)!=set(b):
                continue
            pairs.append(dict(dataset=dataset,cap=cap,a=method,b=other,
                              **describe({key:a[key]-b[key] for key in a})))
    return dict(methods=summary,pairs=pairs)


def run(args):
    docs = args.docs
    tasks = json.loads((docs/"manifest.json").read_text())["tasks"]
    test = json.loads((docs/"test.json").read_text()) if args.test else {}
    split = "test" if test else "train"
    arrays = {}
    folder = args.models
    rows = []
    args.output.mkdir(exist_ok=True,parents=True)
    for line in (folder/"replay.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["k"]!=100 or row["method"] not in METHODS:
            continue
        paths = row["paths"]
        shared,task = export.read_pair(folder,paths)
        if export.sha(task)!=row["task_sha"]:
            raise ValueError("Task digest mismatch")
        spec = tasks[row["task"]]
        name = spec["dataset"]
        selected = export_rate.select((shared,task),CAPS[name])
        model = export.decode(shared,task)
        if name not in arrays:
            arrays[name] = data.read(getattr(args,name),name)[0][split]
        groups = test[row["task"]] if test else spec["hold"]
        ids = np.concatenate(groups)
        labels = np.repeat(np.arange(len(groups)),list(map(len,groups)))
        f = features(model,arrays[name][ids])
        ref = f@model["head"][:-1]+model["head"][-1]
        if export.sha(ref.argmax(1).astype("u1").tobytes()) != row["predictions_sha256"]:
            raise ValueError("Baseline replay differs")
        for cap in CAPS[name]:
            report = {k:row[k] for k in ("task","method","seed","support","n")}
            report.update(cap=cap,dataset=name,bits=None)
            if cap in selected:
                bits,pair = selected[cap]
                head = export.decode(*pair)["head"]
                y = (f@head[:-1]+head[-1]).argmax(1)
                report.update(bits=bits,bytes=len(pair[0])/16+len(pair[1]),
                              correct=int((y==labels).sum()),changed=int((y!=ref.argmax(1)).sum()),
                              task_sha=export.sha(pair[1]),pred_sha=export.sha(y.astype("u1").tobytes()))
                if report["bytes"]>cap:
                    raise ValueError("Over budget")
                if args.samples and row["seed"]==row["support"]==0 and row["task"] in ("c12","c10all"):
                    report["paths"] = export.save(args.output/"models",pair)
            rows.append(report)
    if not rows:
        raise ValueError("No eligible records")
    (args.output/"records.jsonl").write_text("".join(json.dumps(r,separators=(",",":"))+"\n" for r in rows))
    result = summarize(rows)
    result["split"] = "test" if test else "validation"
    (args.output/"summary.json").write_text(json.dumps(result,indent=2)+"\n")
    for p in result["pairs"]:
        if p["b"]=="free_static":
            print(p["dataset"],p["cap"],p["n"],*(round(p[k],3) for k in ("mean","lo","hi")))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models",type=Path,help="output of export_audit.py --keep-all")
    p.add_argument("output",type=Path)
    p.add_argument("--docs",type=Path,default=Path("docs/mosaic4"))
    p.add_argument("--test",action="store_true",help="after freeze only")
    p.add_argument("--samples",action="store_true")
    p.add_argument("--c100",type=Path,default=Path("/tmp/mosaic3_data_7f7a2ea/cifar-100-binary.tar.gz"))
    p.add_argument("--c10",type=Path,default=Path("/tmp/mosaic4_rgb/cifar-10-binary.tar.gz"))
    run(p.parse_args())

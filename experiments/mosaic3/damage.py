"""Predeclared post-training interventions. See docs/mosaic3/interventions.md."""
import argparse
import ctypes
import gzip
import hashlib
import json
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

if __package__:
    from . import bits, data, reference, stats
else:
    import bits, data, reference, stats

FRACTIONS = (10,25,50,100)
MODES = ("all","bridges","matched")


def damaged(routes, task, seed, rep, trial):
    """Yield paired masks using common ranks and offsets within each cell."""
    rng = np.random.Generator(np.random.PCG64([31073,task,seed,rep,trial]))
    order = rng.random(routes.shape).argsort(axis=1,kind="stable")
    delta = rng.integers(1,4,size=routes.shape,dtype=np.int64)
    bridge = routes>=2
    rank = order.argsort(axis=1)
    b_rank = np.take_along_axis(np.take_along_axis(bridge,order,axis=1).cumsum(1),rank,axis=1)
    alternative = (routes+delta)%4
    for f in FRACTIONS:
        k = (f*routes.shape[1]+50)//100
        b = (f*bridge.sum(1,keepdims=True)+50)//100
        for name,mask in zip(MODES,(rank<k,bridge & (b_rank<=b),rank<b)):
            yield f"{name}{f}",np.where(mask,alternative,routes),int(mask.sum())


def quant(tensor, n):
    v = np.asarray(tensor,dtype=np.float32)
    q = (1<<(n-1))-1
    scale = np.maximum(np.abs(v).max(),np.float32(1e-12))/np.float32(q)
    return np.clip(np.rint(v/scale),-q,q)*scale


def quantized(net, n, where):
    mod = net.copy()
    budget = bits.count(net)["detail"]
    if where in ("bank","both"):
        mod["bank"] = quant(net["bank"],n)
        budget["shared"]["bank"] = n*2*net["K"]+32
    if where in ("head","both"):
        for k in ("head","bias"):
            mod[k] = quant(net[k],n)
        budget["per_task"]["head"] = n*(net["W"]+1)*net["C"]+64
    for part in budget.values():
        part["padding"] = 0
        part["padding"] = -sum(part.values())%8
    return mod,[sum(budget[k].values()) for k in ("shared","per_task")]


class Static:
    """Validate shapes and predecode edges once. Execution allocates no native buffers."""
    def __init__(self,so,net,x):
        w,l,c = (net[k] for k in ("W","L","C"))
        if not (16<=w<=4096 and 1<=l<=256 and 1<=c<=256 and
                x.shape[1]==w and 1<=len(x)<=65536 and not net["free"]):
            raise ValueError("invalid shape")
        self.x = np.ascontiguousarray(x.T,dtype=np.float64)
        self.buf = np.empty((3,w,len(x)),np.float64)
        self.y = np.empty((c,len(x)),np.float64)
        self.W,self.L,self.C = w,l,c
        f = ctypes.CDLL(str(Path(so).resolve())).mosaic_cpu
        f.argtypes = [ctypes.c_int]*4+[ctypes.c_void_p]*7
        f.restype = None
        self.run = f
        self.compile_weights(net)
        self.compile_routes(net)

    def compile_weights(self,net):
        self.weights = np.ascontiguousarray(reference.decode(net),dtype=np.float64)
        self.head,self.bias = (np.ascontiguousarray(net[k],dtype=np.float64) for k in ("head","bias"))
        if (self.weights.shape != (self.L,self.W,2,2,2) or
                self.head.shape != (self.W,self.C) or self.bias.shape != (self.C,)):
            raise ValueError("incompatible weights")

    def compile_routes(self,net):
        self.src = np.ascontiguousarray([s for s,_ in reference.wiring(net)],dtype=np.int32)
        if self.src.shape != (self.L,self.W) or self.src.min()<0 or self.src.max()>=self.W:
            raise ValueError("incompatible ports")

    def __call__(self):
        arrays = (self.x,self.src,self.weights,self.head,self.bias,self.buf,self.y)
        self.run(self.W,self.L,self.C,self.x.shape[1],*(v.ctypes.data for v in arrays))
        return self.y.T


@lru_cache(None)
def query(root,split,task,width):
    if width not in (64,128,256):
        raise ValueError(width)
    h,w = {64:(8,8),128:(8,16),256:(16,16)}[width]
    x,y,ids = data.load(root,"cifar",task,split)
    z = x.astype(np.float32).mean(1)/np.float32(127.5)-1
    z = z.reshape(len(z),h,32//h,w,32//w).mean((2,4))
    return z.reshape(len(z),width),y,data.idhash(ids)


def evaluate(so,net,row,x,y):
    static = Static(so,net,x)
    base = static()
    err = float(np.max(np.abs(base-reference.infer(net,x))))
    if not err<1e-9:
        raise ValueError(("cpu-vs-numpy",err,row["id"]))
    p = base.argmax(1)
    digest = hashlib.sha256(p.astype("u1").tobytes()).hexdigest()
    result = {k:row[k] for k in ("id","task","seed","rep","method")}
    result.update(n=len(y),correct=int((p==y).sum()),cpu_hash=digest,gpu_hash=row["pred_hash"],
                  gpu_correct=row["correct"],max_error=err,noise={},quant={},bits={})
    raw = bits.count(net)
    result["bits"]["raw"] = [raw["shared"],raw["per_task"]]
    cfg = row["config"]
    for n in (2,4,8):
        for where in (("both",) if n==8 else ("bank","head","both")):
            name = f"q{n}_{where}"
            q,price = quantized(net,n,where)
            static.compile_weights(q)
            v = static().argmax(1)
            result["quant"][name] = int((v==y).sum())
            result["bits"][name] = price
            if n==8 and "q8_correct" in row["stats"]:
                i = cfg["tasks"].index(row["task"])
                result["gpu_q8"] = row["stats"]["q8_correct"][i]
                result["gpu_q8_agree"] = row["stats"]["q8_agree"][i]
                result["cpu_q8_agree"] = int((v==p).sum())
    if net["route"]=="learned":
        static.compile_weights(net)
        routes = np.array(net["routes"])
        for j in range(3):
            for key,routes_new,count in damaged(routes,row["task"],row["seed"],row["rep"],j):
                static.compile_routes(dict(net,routes=routes_new))
                good = int((static().argmax(1)==y).sum())
                r = result["noise"].setdefault(key,dict(count=count,correct=[]))
                r["correct"].append(good)
    return result


def summarize(rows):
    report = {}
    for method in ("ff","fl","hf","hl"):
        group = [row for row in rows if row["method"]==method]
        if not group:
            raise ValueError(method)
        assert all(r["bits"]==group[0]["bits"] for r in group)
        axes = [sorted({r[k] for r in group}) for k in ("task","seed","rep")]
        shape = tuple(map(len,axes))
        group.sort(key=lambda r:(r["task"],r["seed"],r["rep"]))
        assert len(set((r["task"],r["seed"],r["rep"]) for r in group))==len(group)==np.prod(shape)
        assert all(r["n"]==500 for r in group)
        acc = np.array([r["correct"]/5 for r in group])
        gpu_q8 = [r for r in group if "gpu_q8" in r]
        block = dict(axes=axes,n=len(group),baseline=float(acc.mean()),
            hash_mismatches=sum(r["cpu_hash"]!=r["gpu_hash"] for r in group),
            acc_mismatches=sum(r["correct"]!=r["gpu_correct"] for r in group),
            error=max(r["max_error"] for r in group),gpu_q8=len(gpu_q8),
            q8_mismatches=sum(r["quant"]["q8_both"]!=r["gpu_q8"] for r in gpu_q8),
            q8_agree_mismatches=sum(r["cpu_q8_agree"]!=r["gpu_q8_agree"] for r in gpu_q8),
            bits=group[0]["bits"],noise={},quant={})
        for key in group[0]["quant"]:
            loss = acc-np.array([r["quant"][key]/5 for r in group])
            block["quant"][key] = stats.interval(loss.reshape(shape),family=28)
        if method in ("fl","hl"):
            for f in FRACTIONS:
                loss = {}
                for name in MODES:
                    key = f"{name}{f}"
                    assert all(len(r["noise"][key]["correct"])==3 for r in group)
                    loss[name] = acc-np.array([np.mean(r["noise"][key]["correct"])/5 for r in group])
                    block["noise"][key] = dict(stats.interval(loss[name].reshape(shape),family=32),
                        count=float(np.mean([r["noise"][key]["count"] for r in group])))
                assert block["noise"][f"bridges{f}"]["count"]==block["noise"][f"matched{f}"]["count"]
                delta = loss["bridges"]-loss["matched"]
                block["noise"][f"excess{f}"] = stats.interval(delta.reshape(shape),family=32)
        report[method] = block
    assert all(r["axes"]==report["ff"]["axes"] for r in report.values())
    return report


def records(path):
    if path.is_dir():
        for p in sorted(path.glob("*.json")):
            yield json.loads(p.read_text())
    else:
        with (gzip.open if path.suffix==".gz" else open)(path,"rt") as f:
            for line in f:
                yield json.loads(line)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root")
    parser.add_argument("so")
    parser.add_argument("logs",type=Path)
    parser.add_argument("models",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--prefix",required=True)
    parser.add_argument("--freeze")
    args = parser.parse_args()
    split = "test" if args.freeze else "val"
    tasks = range(16,20) if args.freeze else range(12,16)
    logs = {r["id"]:r for r in records(args.logs) if r["id"].startswith(args.prefix)
            and r["dataset"]=="cifar" and r["task"] in tasks and r["shot"]==20
            and r["method"] in ("ff","fl","hf","hl")}
    if not logs or any((r["phase"]=="test") != bool(args.freeze) or
                       r.get("freeze")!=args.freeze for r in logs.values()):
        raise ValueError("split or freeze mismatch")
    args.out.mkdir(parents=True,exist_ok=True)
    started = time.monotonic()
    rows = []
    for net in records(args.models):
        if net["id"] not in logs:
            continue
        r = logs.pop(net["id"])
        x,y,h = query(args.root,split,r["task"],net["W"])
        if r["query"]["ids_hash"]!=h:
            raise ValueError("query identity mismatch")
        rows.append(evaluate(args.so,net,r,x,y))
        if len(rows)%50==0:
            print(len(rows),len(logs),round(time.monotonic()-started,2),flush=True)
    if logs:
        raise ValueError(("missing models",len(logs)))
    summary = summarize(rows)
    for name,content in (("raw.jsonl.gz",b"".join((json.dumps(r,separators=(",",":"))+"\n").encode()
                                                 for r in rows)),
                         ("summary.json",json.dumps(summary,indent=2).encode())):
        dst = args.out/name
        tmp = dst.with_suffix(".tmp")
        tmp.write_bytes(gzip.compress(content,mtime=0) if name.endswith(".gz") else content)
        tmp.replace(dst)
    print("done",len(rows),round(time.monotonic()-started,2))


if __name__=="__main__":
    main()

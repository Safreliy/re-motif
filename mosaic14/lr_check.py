"""Select LR from paired final dev NLL. Never open a test or a checkpoint."""
import argparse
import hashlib
import json
import math
from pathlib import Path

DATA_SHA = "f7da1626a1468f48f5897932eaa7fd68cb33fd40f5a3222ea3e6ff924dcc57c1"
GRID = (.0015, .003)


def require(cond, reason):
    if not cond:
        raise ValueError(reason)


def score(rows, seed, lr, steps):
    first, last = rows[0], rows[-1]
    cfg = first["config"]
    require(first["event"]=="start" and last["event"]=="end", "unfinished")
    require(first["data_sha256"]==DATA_SHA, "wrong corpus")
    require(cfg["seed"]==seed and cfg["lr"]==lr, "label mismatch")
    require(cfg["steps"]==steps==last["step"] and last["tokens"]==steps*8192, "budget")
    seq=cfg.get("seq",cfg["model"].get("seq",256))
    require(seq*cfg["batch"]==8192 and not cfg.get("wall_s"), "batch or clock")
    require(not cfg.get("dev_docs"), "truncated dev")
    final=[row for row in rows if row["event"]=="dev" and row["step"]==steps]
    require(len(final)==1,"missing/duplicate endpoint")
    dev=final[0]
    docs=dev["docs"]
    require([d["id"] for d in docs]==list(range(60)), "document order")
    lengths=[d["n_tokens"] for d in docs]
    require(min(lengths)>0 and sum(lengths)==dev["n_tokens"]==321863, "target counts")
    total=math.fsum(d["nll_sum"] for d in docs)
    require(math.isfinite(total) and math.isclose(total,dev["nll_sum"],rel_tol=1e-12), "NLL")
    nll=total/sum(lengths)
    require(math.isclose(math.exp(nll),dev["ppl"],rel_tol=1e-12), "PPL")
    require(last["train_s"]==dev["train_s"] and last["train_s"]>0, "duration")
    fixed={k:v for k,v in cfg.items() if k not in ("lr","seed")}
    return fixed,lengths,dict(seed=seed,lr=lr,nll=nll,ppl=dev["ppl"],
                              train_s=last["train_s"],tokens_s=last["tokens"]/last["train_s"])


def select(root, name, seeds=(197,), steps=4096):
    cells=[]
    baseline=None
    for seed in seeds:
        for lr in GRID:
            label=f"{name}_{seed}_{lr}"
            path=root/label/"metrics.jsonl"
            raw=path.read_bytes()
            cfg,lengths,cell=score([json.loads(line) for line in raw.splitlines()],seed,lr,steps)
            if baseline is None:
                baseline=(cfg,lengths)
            require(baseline==(cfg,lengths), "different settings or documents")
            cells.append(dict(run=label,metrics_sha256=hashlib.sha256(raw).hexdigest(),**cell))
    means={lr:math.fsum(c["nll"] for c in cells if c["lr"]==lr)/len(seeds) for lr in GRID}
    best=min(GRID,key=lambda x:(means[x],x))
    return dict(name=name,config=baseline[0],cells=cells,mean_dev_nll=means,lr=best,
                high_vs_low_pct=100*math.expm1(means[GRID[1]]-means[GRID[0]]))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("names",nargs="+")
    p.add_argument("--steps",type=int,default=4096)
    p.add_argument("--include-211",action="store_true")
    args=p.parse_args()
    seeds=(197,211) if args.include_211 else (197,)
    report={}
    for name in args.names:
        try:
            report[name]=select(args.root,name,seeds,args.steps)
        except (OSError,ValueError,IndexError,KeyError) as e:
            report[name]={"error":str(e)}
    print(json.dumps(report,indent=2,allow_nan=False))
    if any("error" in v for v in report.values()):
        raise SystemExit(1)

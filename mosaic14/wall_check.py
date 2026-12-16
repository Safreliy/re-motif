"""Recompute wall budgets and expose data reuse from per-step traces alone."""
import argparse
import json
import math
from pathlib import Path
from statistics import median

from lr_check import DATA_SHA, require

TRAIN_LEN=40250412
WALL=48.
MODELS=("hier_both","flat_both","narrow","wide","tied","two_stage","c_slow")
SEEDS=(101,113,127,139,151,163)


def check_trace(trace,peak):
    elapsed=0.
    durations=[]
    for t,lr in trace:
        require(math.isfinite(t) and t>elapsed and elapsed<WALL,"invalid step boundary")
        u=elapsed/WALL
        scale=u/.05 if u<=.05 else .55+.45*math.cos(math.pi*(u-.05)/.95)
        require(math.isclose(lr,peak*scale,rel_tol=1e-12,abs_tol=1e-15),"incorrect time LR")
        durations.append(t-elapsed)
        elapsed=t
    require(elapsed>=WALL,"truncated trace")
    return durations


def analyze(rows,seed,selection,*,save=True):
    require([r["event"] for r in rows]==["start","train","dev","end"],"wall event order")
    start,train,dev,end=rows
    cfg=start["config"]
    require(start["data_sha256"]==DATA_SHA,"corpus")
    require(cfg==dict(selection["config"],seed=seed,lr=selection["lr"],save=save,
                      wall_s=48,warmup=204),"plan mismatch")
    trace=dev["trace"]
    dt=check_trace(trace,cfg["lr"])
    n=len(trace)*8192
    elapsed=trace[-1][0]
    prior=trace[-2][0] if len(trace)>1 else 0.
    for row in (train,dev,end):
        require((row["step"],row["tokens"],row["train_s"])==(len(trace),n,elapsed),"budget fields")
    require(dev["before_last_s"]==end["prior_step_s"]==prior,"last completed step")
    require(dev["overshoot_s"]==end["wall_overrun_s"]==elapsed-WALL,"overshoot")
    require(dev["repeated_targets"]==max(0,n-TRAIN_LEN),"repeated targets")
    require(math.isclose(train["tokens_s"],n/elapsed,rel_tol=1e-12),"throughput")
    docs=dev["docs"]
    require([d["id"] for d in docs]==list(range(60)),"dev ids")
    require(sum(d["n_tokens"] for d in docs)==dev["n_tokens"]==321863,"dev size")
    nll=math.fsum(d["nll_sum"] for d in docs)
    require(math.isclose(nll,dev["nll_sum"],rel_tol=1e-12),"dev total")
    ppl=math.exp(nll/dev["n_tokens"])
    require(math.isclose(ppl,dev["ppl"],rel_tol=1e-12),"dev perplexity")
    return dict(seed=seed,steps=len(trace),tokens=n,train_s=elapsed,overshoot_s=elapsed-WALL,
                tokens_s=n/elapsed,repeated_targets=max(0,n-TRAIN_LEN),
                unique_positions=min(n,TRAIN_LEN),wrap_transitions=n//TRAIN_LEN,
                first_step_s=dt[0],median_step_s=median(dt),max_step_s=max(dt),dev_ppl=ppl)


def campaign(root,selection,*,extra_fixed=False):
    result={}
    prefix="extra_wall_" if extra_fixed else "wall_"
    for name in (("c_fixed",) if extra_fixed else MODELS):
        rows=[]
        for seed in SEEDS:
            f=root/f"{prefix}{name}_{seed}"/"metrics.jsonl"
            rows.append(analyze([json.loads(x) for x in f.read_text().splitlines()],seed,selection[name],save=not extra_fixed))
        result[name]=dict(runs=rows,median_tokens_s=median(r["tokens_s"] for r in rows),
                          max_overshoot_s=max(r["overshoot_s"] for r in rows),
                          repeated_runs=sum(r["repeated_targets"]>0 for r in rows))
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("raw",type=Path)
    p.add_argument("selection",type=Path)
    p.add_argument("--extra-fixed",action="store_true",help="Only the six additional dev-only fixed runs")
    args=p.parse_args()
    print(json.dumps(campaign(args.raw,json.loads(args.selection.read_text()),extra_fixed=args.extra_fixed),indent=2,allow_nan=False))

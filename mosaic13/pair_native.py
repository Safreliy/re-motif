"""Paired dev-only checks for Native Mosaic. No model, GPU, or test access."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def read(folder):
    rows = [json.loads(s) for s in (folder/"metrics.jsonl").read_text(
        encoding="utf-8-sig").splitlines()]
    head = rows[0]
    require(head["event"]=="start" and rows[-1]["event"]=="end", folder)
    cfg = head["config"]
    model = cfg["model"]
    require(not cfg.get("evolution"), "expected native controls")
    dev = [r for r in rows if r["event"]=="dev"]
    steps = cfg["steps"]
    interval = cfg.get("eval_every",steps)
    require([r["step"] for r in dev]==[*range(interval,steps,interval),steps], folder)
    b = cfg["batch"]
    t = cfg.get("seq",model.get("seq",256))
    counts = [d["n_tokens"] for d in dev[0]["docs"]]
    require(counts and min(counts)>0, "empty documents")
    for r in dev:
        docs = r["docs"]
        require([d["id"] for d in docs]==list(range(len(counts))), "document IDs")
        require([d["n_tokens"] for d in docs]==counts, "document sizes")
        require(sum(counts)==r["n_tokens"] and r["tokens"]==r["step"]*b*t, folder)
        nll = math.fsum(d["nll_sum"] for d in docs)
        require(math.isclose(nll,r["nll_sum"],rel_tol=1e-9), "NLL mismatch")
        require(math.isclose(math.exp(nll/sum(counts)),r["ppl"],rel_tol=1e-9), "PPL mismatch")
    times = np.array([r["train_s"] for r in dev])
    require(times[0]>0 and np.all(np.diff(times)>0), "nonmonotone time")
    losses = np.array([[d["nll_sum"] for d in r["docs"]] for r in dev])
    # Only implementation and logging details may differ across replicates.
    settings = {k:v for k,v in cfg.items() if k not in (
        "seed","model","save","eval_every","log_every","seq","evolution")}
    geometry = tuple(model.get(k,default) for k,default in (
        ("d",256),("heads",4),("layers",6),("vocab",4096)))
    match = (head["data_sha256"],counts,t,settings,geometry)
    return dict(name=folder.name, seed=cfg["seed"], settings=match, model=model,
                times=times, losses=losses, tokens=dev[-1]["tokens"], params=head["params"])


def interpolate(run, seconds):
    times = run["times"]
    require(times[0]<=seconds<=times[-1], "no common observed time")
    j = times.searchsorted(seconds)
    if seconds==times[j]:
        return run["losses"][j]
    weight = (seconds-times[j-1])/(times[j]-times[j-1])
    return (1-weight)*run["losses"][j-1]+weight*run["losses"][j]


def estimate(diff, counts, draws):
    """Geometric ratios over seeds. Paired document resamples, fixed seeds."""
    per_seed = 100*np.expm1(diff.sum(1)/counts.sum())
    pooled = diff.mean(0)
    bootstrap = 100*np.expm1(pooled[draws].sum(1)/counts[draws].sum(1))
    return dict(delta_pct=100*math.expm1(pooled.sum()/counts.sum()),
                seed_deltas_pct=per_seed.tolist(),
                seed_sd_pp=float(per_seed.std(ddof=1)) if len(diff)>1 else None,
                document_ci_pct=np.quantile(bootstrap,[.025,.975]).tolist())


def compare(pairs, resamples=10000):
    require(bool(pairs), "empty cohort")
    seeds = [a["seed"] for a,b in pairs]
    require(len(set(seeds))==len(pairs), "duplicate seed")
    a0,b0 = pairs[0]
    counts = np.array(a0["settings"][1])
    draws = np.random.default_rng(1302).integers(0,len(counts),size=(resamples,len(counts)))
    times, fixed, equal, timing = [], [], [], []
    for a,b in pairs:
        require(a["seed"]==b["seed"], "unpaired seed")
        require(a["settings"]==b["settings"]==a0["settings"], "run conditions differ")
        for run,ref in ((a,a0),(b,b0)):
            require(run["model"]==ref["model"] and run["params"]==ref["params"],
                    "mixed model family")
        seconds = min(a["times"][-1],b["times"][-1])
        times.append(float(seconds))
        fixed.append(a["losses"][-1]-b["losses"][-1])
        equal.append(interpolate(a,seconds)-interpolate(b,seconds))
        timing.append(float(b["times"][-1]/a["times"][-1]))
    return dict(pairs=[[a["name"],b["name"]] for a,b in pairs],seeds=seeds,
                tokens=a0["tokens"],common_seconds=times,throughput_ratios=timing,
                params=[a0["params"],b0["params"]],
                equal_tokens=estimate(np.stack(fixed),counts,draws),
                equal_time=estimate(np.stack(equal),counts,draws))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pair",action="append",nargs=2,required=True,type=Path,
                   metavar=("VARIANT_DIR","CONTROL_DIR"))
    args=p.parse_args()
    print(json.dumps(compare([(read(a),read(b)) for a,b in args.pair]),
                     indent=2,allow_nan=False))

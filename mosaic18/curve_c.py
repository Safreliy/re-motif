"""Compare matched, fixed-step dev runs. Example: python -m mosaic18.curve_c runs w640g05 w768g05 w896g05"""
import argparse
import csv
import json
import math
from pathlib import Path
import sys
import numpy as np


def read(path):
    def obj(name):
        return json.loads((path/name).read_text(encoding="utf8"))
    a, r = obj("args.json"), obj("result.json")
    if r["step"] != a["steps"] or a["seconds"] or r["tokens"] != r["step"]*8192:
        raise ValueError(f"{path} must be a completed fixed-step run")
    times = {m["step"]:m["seconds"] for m in map(json.loads,(path/"metrics.jsonl").read_text().splitlines())}
    points = {int(p.stem[4:]):obj(p.name) for p in path.glob("dev_*.json")}
    points[r["step"]] = r["dev"]
    steps = sorted(points)
    x = [times[i] for i in steps]
    losses = np.array([[d["nll_sum"] for d in points[s]["docs"]] for s in steps])
    keys = [(d["doc_id"], d["tokens"]) for d in r["dev"]["docs"]]
    if not all([(d["doc_id"], d["tokens"]) for d in p["docs"]] == keys for p in points.values()):
        raise ValueError("dev order")
    hashes = r
    if path.name in {"n05","n075","m05","m075","mg05"} and "init_rest_sha256" not in r:
        recon = json.loads((path.parent/"reconstructed_v1.json").read_text())
        if recon["seed"] != r["seed"] or recon["train_sha256"] != r["files"]["train.bin"]:
            raise ValueError("incompatible reconstruction")
        hashes = recon["versions"]["core.v1.train"][r["variant"]]
        print(path.name, "using CPU-reconstructed v1 hashes", file=sys.stderr)
    signature = (keys, r["seed"], hashes["init_rest_sha256"], hashes["stream_sha256"], r["files"],
                 r["step"], a["lr"], a.get("ffn_lr"), a.get("local_lr"), a.get("graph",False), a.get("deterministic",False))
    return signature, x, losses, r["tokens"]


def compare(paths, allow_lr_change=False, seconds=None):
    data = [read(p) for p in paths]
    sig = data[0][0]
    def comparable(signature):
        return signature[:6]+signature[9:] if allow_lr_change else signature
    if any(comparable(row[0]) != comparable(sig) for row in data):
        raise ValueError("incompatible runs")
    n = np.array([size for _,size in sig[0]])
    t = min(x[-1] for _,x,_,_ in data) if seconds is None else seconds
    rng = np.random.default_rng(180701)
    counts = rng.multinomial(len(n), np.full(len(n),1/len(n)),size=10000)
    finals, timed = [], []
    for p, (_, x, losses, tokens) in zip(paths,data):
        if len(x)<2 or not x[0]<=t<=x[-1]:
            raise ValueError("no overlapping interval")
        nll = losses.sum(axis=1)/n.sum()
        finals.append(losses[-1])
        timed.append(np.array([np.interp(t,x,col) for col in losses.T]))
        left = max(0,int(np.searchsorted(x,t))-1)
        yield dict(run=p.name,seconds=x[-1],tok_s=tokens/x[-1],ppl_end=math.exp(nll[-1]),
                   t_common=t,ppl_common=math.exp(np.interp(t,x,nll)),
                   left_s=x[left],left_ppl=math.exp(nll[left]))
    for path,loss,at_time in zip(paths[1:],finals[1:],timed[1:]):
        delta = loss-finals[0]
        pct = 100*np.expm1((counts@delta)/(counts@n))
        dt = at_time-timed[0]
        pct_t = 100*np.expm1((counts@dt)/(counts@n))
        print(path.name,"vs",paths[0].name,"end %",100*math.expm1(delta.sum()/n.sum()),
              "doc CI",np.percentile(pct,[2.5,97.5]),"wins",sum(delta<0),
              "common time %",100*math.expm1(dt.sum()/n.sum()),
              "doc CI",np.percentile(pct_t,[2.5,97.5]),file=sys.stderr)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("ids", nargs="+")
    parser.add_argument("--allow-lr-change", action="store_true", help="compare LR recipes on matched runs")
    parser.add_argument("--seconds", type=float, help="common target within observed interval")
    args = parser.parse_args()
    rows = list(compare([args.root/name for name in args.ids], args.allow_lr_change, args.seconds))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)

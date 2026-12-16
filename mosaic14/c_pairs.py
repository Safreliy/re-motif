"""Paired analysis of main equal-token dev runs. Never reads test logs."""
import argparse
import json
import math
import zipfile
from pathlib import Path

import numpy as np

if __package__:
    from .c_summary import audit, check
else:
    from c_summary import audit, check


SEEDS = (101, 113, 127, 139, 151, 163)
MODELS = ("c_slow", "c_fixed", "hier_both", "flat_both", "narrow", "wide", "tied", "two_stage")


def contrast(delta, counts, indices):
    """delta[seed, document] is paired total NLL, preserving length weights."""
    by_seed = delta.sum(axis=1) / counts.sum()
    estimate = by_seed.mean()
    interval = None
    if len(by_seed) == len(SEEDS):
        half = 2.570581835636305 * by_seed.std(ddof=1) / math.sqrt(len(SEEDS))
        interval = (100*np.expm1([estimate-half, estimate+half])).tolist()
    by_doc = delta.mean(axis=0)
    sample = by_doc[indices].sum(axis=1) / counts[indices].sum(axis=1)
    return dict(ppl_pct_by_seed=(100*np.expm1(by_seed)).tolist(),
                ppl_pct=100*math.expm1(estimate), seed_ci95_pct=interval,
                doc_ci95_pct=(100*np.expm1(np.quantile(sample,[.025,.975]))).tolist(),
                better_docs=int((by_doc<0).sum()))


def verify_wall(dev, end, cfg):
    check(cfg["wall_s"] == 48 and cfg["batch"] == 32, "wall config")
    trace = dev["trace"]
    check(len(trace) == end["step"] and end["tokens"] == len(trace)*8192, "wall tokens")
    previous = 0.
    for elapsed, lr in trace:
        check(previous < elapsed and previous < 48, "time trace")
        fraction = previous/48
        factor = (fraction/.05 if fraction <= .05 else
                  .55+.45*math.cos(math.pi*(fraction-.05)/.95))
        check(math.isclose(lr, cfg["lr"]*factor, abs_tol=1e-12), "wall LR")
        previous = elapsed
    check(previous == end["train_s"] == dev["train_s"] and previous >= 48, "end time")
    check(end["prior_step_s"] == trace[-2][0] == dev["before_last_s"], "prior time")
    return dict(steps=len(trace), tokens=end["tokens"], repeated=dev["repeated_targets"],
                overshoot_s=previous-48)


def analyze(root, seeds=SEEDS, reserve=False, wall=False):
    check(not (reserve and wall), "different campaigns")
    models = ("extra_c_balanced","extra_c_replay","c_slow","c_fixed") if reserve else MODELS
    rows, reference = {}, None
    for name in models:
        rows[name] = []
        for seed in seeds:
            prefix = ("extra_wall_" if name == "c_fixed" else "wall_") if wall else ""
            path = root / f"{prefix}{name}_{seed}" / "metrics.jsonl"
            records = list(map(json.loads, path.read_bytes().splitlines()))
            start, end = records[0], records[-1]
            cfg = start["config"]
            check(start["event"] == "start" and end["event"] == "end", str(path))
            check((cfg["seed"],cfg["lr"]) == (seed,.0015), f"wrong seed or LR {path}")
            if not wall:
                check((end["tokens"],end["step"]) == (33554432,4096), f"wrong budget {path}")
            dev = next(r for r in reversed(records) if r["event"] == "dev")
            check(dev["step"] == end["step"], f"missing final dev {path}")
            docs = dev["docs"]
            key = (start["data_sha256"], [(d["id"],d["n_tokens"]) for d in docs])
            if reference is None:
                reference = key
                counts = np.array([d["n_tokens"] for d in docs])
                check(len(counts)==60 and counts.sum()==321863, "expected full XIV dev")
            check(key == reference, f"different dev documents {path}")
            sums = np.array([d["nll_sum"] for d in docs])
            check(math.isclose(sums.sum(),dev["nll_sum"]), f"NLL mismatch {path}")
            row = dict(seed=seed, sums=sums, dev_ppl=math.exp(sums.sum()/counts.sum()),
                       train_s=end["train_s"], train_tokens_s=end["tokens"]/end["train_s"])
            trace = [r for r in records if r["event"] == "dev"]
            if wall:
                check(len(trace)==1, "wall dev must be at end")
                row.update(verify_wall(dev,end,cfg))
            else:
                check([r["step"] for r in trace] == [1024,2048,3072,4096], "dev schedule")
            row["trace_nll"] = [r["nll_sum"]/r["n_tokens"] for r in trace]
            if name.startswith(("c_", "extra_c_")):
                verified = audit(path)
                if name.startswith("extra_c_"):
                    replay = name == "extra_c_replay"
                    opts = cfg["model"]["options"]
                    expected = [0,4,0,4,1,5] if replay else [0,4,1,5,0,4]
                    check(opts.get("replay223",False) == replay, "replay flag")
                    check(verified["mode"] == ("fixed" if replay else "balanced"), "mode")
                    check([r[0] for r in start["graph"]["routes"]] == expected, "initial map")
                else:
                    check("c_"+verified["mode"] == name, f"mode mismatch {path}")
                routes = end["graph"]["routes"]
                row.update(verified, first_stage=[r[0] for r in routes],
                           unique_chains=len(set(map(tuple,routes))))
            rows[name].append(row)
    rng = np.random.default_rng(14007)
    indices = rng.integers(0,len(counts),size=(10000,len(counts)))
    nll = {name:np.stack([r.pop("sums") for r in runs]) for name,runs in rows.items()}
    results = {}
    for candidate in models[:2]:
        for baseline in models[1:]:
            if candidate == baseline:
                continue
            summary = contrast(nll[candidate]-nll[baseline], counts, indices)
            diffs = [np.subtract(a["trace_nll"],b["trace_nll"])
                     for a,b in zip(rows[candidate],rows[baseline])]
            if not wall:
                summary["ppl_pct_each_1024_steps"] = (100*np.expm1(np.mean(diffs,axis=0))).tolist()
            ratios = [a["train_tokens_s"]/b["train_tokens_s"]
                      for a,b in zip(rows[candidate],rows[baseline])]
            summary["train_throughput_pct"] = 100*math.expm1(np.log(ratios).mean())
            results[candidate+"_vs_"+baseline] = summary
    return dict(seeds=seeds, wall=wall, complete=tuple(seeds)==SEEDS, split="dev",
                data_sha256=reference[0], rows=rows, contrasts=results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--first-only",action="store_true",help="smoke check, no seed interval")
    p.add_argument("--reserve",action="store_true",help="compare balanced/replay with slow/fixed")
    p.add_argument("--wall", action="store_true",help="direct 48 s dev, fixed is auxiliary")
    args = p.parse_args()
    seeds = SEEDS[:1] if args.first_only else SEEDS
    if args.root.suffix.lower() == ".zip":
        with zipfile.ZipFile(args.root) as archive:
            result = analyze(zipfile.Path(archive)/"raw", seeds, args.reserve, args.wall)
    else:
        result = analyze(args.root, seeds, args.reserve, args.wall)
    print(json.dumps(result, indent=2, allow_nan=False))

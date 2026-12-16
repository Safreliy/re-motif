"""Exploratory dev-only 2x2 analysis, separate from the bypass confirmation."""
import argparse
import json
from pathlib import Path
import numpy as np

if __package__:
    from .pair_native import read, require, interpolate
    from .check_stage import DISCOVERY, estimate
else:
    from pair_native import read, require, interpolate
    from check_stage import DISCOVERY, estimate


def interaction(losses, counts):
    """Input matrices are per-seed, per-document NLL sums. Output is nats/token."""
    delta = losses["both"] + losses["native"] - losses["scale"] - losses["skip"]
    per_seed = delta.sum(axis=1)/counts.sum()
    indices = np.random.default_rng(13).integers(len(counts), size=(2000,len(counts)))
    draws = delta.mean(axis=0)[indices].sum(axis=1)/counts[indices].sum(axis=1)
    return dict(nll={key:(arr.sum(axis=1)/counts.sum()).tolist() for key,arr in losses.items()},
                nats=per_seed.tolist(), mean_nats=float(per_seed.mean()),
                sd_nats=float(per_seed.std(ddof=1)),
                doc_ci_nats=np.quantile(draws,[.025,.975]).tolist())


def paired(runs, control, counts):
    fixed, timed, seconds = [], [], []
    for seed in DISCOVERY:
        a, b = runs["hier_both",seed], runs[control,seed]
        t = float(min(a["times"][-1],b["times"][-1]))
        seconds.append(t)
        fixed.append(a["losses"][-1]-b["losses"][-1])
        timed.append(interpolate(a,t)-interpolate(b,t))
    def ratios(diffs):
        result = estimate(np.stack(diffs),counts)
        # No confirmatory decision in this experiment.
        del result["meets_threshold"]
        return result
    return dict(common_seconds=seconds, equal_tokens=ratios(fixed), equal_time=ratios(timed))


def analyze(root):
    runs, maps = {}, {}
    ref = None
    cells = {"native":{}, "scale":{"stage_scale":"dense"}, "skip":{"stage_skip":True},
             "both":{"stage_scale":"dense", "stage_skip":True}}
    for seed in DISCOVERY:
        for kind in ("shared","hier","flat"):
            for cell, flags in cells.items():
                if kind=="shared" and cell!="native":
                    continue
                key = kind if cell=="native" else kind+"_"+cell
                folder = root/f"{key}_{seed}"
                run = read(folder)
                with (folder/"metrics.jsonl").open(encoding="utf-8-sig") as fp:
                    start = json.loads(next(fp))
                expected = dict(kind=kind,blocks=8,hidden=768,**flags)
                require(run["seed"]==seed and run["model"]==expected, folder.name)
                require(run["tokens"]==33554432 and start["config"]["lr"]==.003 and
                        start["config"]["steps"]==4096 and len(run["settings"][1])==60,
                        "Unexpected protocol")
                signature = (run["settings"],start["budget"])
                if ref is None:
                    ref = signature
                require(signature==ref,"Mismatched data or budget")
                require(maps.setdefault(kind,start["routes"])==start["routes"],"Changed topology")
                runs[key,seed] = run
    counts = np.asarray(ref[0][1])
    result = dict(seeds=DISCOVERY, split="dev", n_tokens=int(counts.sum()),
                  data_sha256=ref[0][0], exploratory=True)
    for kind in ("hier","flat"):
        losses = {}
        for cell in cells:
            key = kind if cell=="native" else kind+"_"+cell
            losses[cell] = np.stack([runs[key,s]["losses"][-1] for s in DISCOVERY])
        result[kind] = interaction(losses,counts)
    result["hier_both_vs_flat_both"] = paired(runs,"flat_both",counts)
    result["hier_both_vs_A"] = paired(runs,"shared",counts)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(json.dumps(analyze(parser.parse_args().root),indent=2,allow_nan=False))

"""Dev-only paired C diagnostics. Stage bypass, topology, and their interaction."""
import argparse
import json
from pathlib import Path

import numpy as np

if __package__:
    from .pair_native import interpolate, read, require
else:
    from pair_native import interpolate, read, require

DISCOVERY = (17,29,43)
REPEAT = (61,73,89)


def estimate(deltas, counts):
    """Paired log PPL differences over fixed seeds and common documents."""
    per_seed = deltas.sum(axis=1) / counts.sum()
    pooled = deltas.mean(axis=0)
    draws = np.random.default_rng(13).integers(len(counts),size=(2000,len(counts)))
    ratios = np.exp(pooled[draws].sum(axis=1) / counts[draws].sum(axis=1))
    ci = np.quantile(ratios,[.025,.975])
    ratio = float(np.exp(per_seed.mean()))
    return dict(geometric_ratio=ratio, ratios=np.exp(per_seed).tolist(),
                sd_log=float(np.std(per_seed,ddof=1)), doc_ci=ci.tolist(),
                meets_threshold=bool(len(per_seed)==3 and np.all(per_seed<0)
                                     and ratio<=.97 and ci[1]<1))


def check(root, seeds, variant="skip"):
    require(seeds in (DISCOVERY, REPEAT), "Expected one registered triplet")
    require(variant in ("scale","skip"), "Unknown intervention")
    h, f = "hier_"+variant, "flat_"+variant
    contrasts = {
        "hier_effect": {h:1,"hier":-1},
        "flat_effect": {f:1,"flat":-1},
        "topology": {h:1,f:-1},
        "vs_A": {h:1,"shared":-1},
        "interaction": {h:1,"hier":-1,f:-1,"flat":1},
    }
    cohorts, settings, budget = [], None, None
    for seed in seeds:
        series = {}
        for key in ("shared","hier","flat",h,f):
            folder = root/f"{key}_{seed}"
            data = read(folder)
            with (folder/"metrics.jsonl").open(encoding="utf-8-sig") as fp:
                head = json.loads(next(fp))
            settings = data["settings"] if settings is None else settings
            budget = head["budget"] if budget is None else budget
            require(settings==data["settings"] and budget==head["budget"], "Conditions differ")
            require(data["seed"]==seed and data["tokens"]==33554432 and
                    len(settings[1])==60 and head["config"]["lr"]==.003, "Wrong protocol")
            base = key.split("_")[0]
            expected = dict(kind=base,blocks=8,hidden=768)
            if key in (h,f):
                expected.update({"stage_skip":True} if variant=="skip" else {"stage_scale":"dense"})
                require(head["routes"]==series[base]["routes"], "Changed route matrix")
            require(data["model"]==expected, f"Unexpected config for {folder}")
            series[key] = dict(data,routes=head["routes"])
        cohorts.append(series)
    counts = np.asarray(settings[1])
    result = {}
    for name, terms in contrasts.items():
        fixed, timed, common = [], [], []
        for series in cohorts:
            t = min(series[k]["times"][-1] for k in terms)
            common.append(float(t))
            fixed.append(sum(sign*series[k]["losses"][-1] for k,sign in terms.items()))
            timed.append(sum(sign*interpolate(series[k],t) for k,sign in terms.items()))
        result[name] = dict(terms=terms, common_seconds=common,
                            equal_tokens=estimate(np.stack(fixed),counts),
                            equal_time=estimate(np.stack(timed),counts))
    hierarchy = all(result[name]["equal_tokens"]["meets_threshold"] and
                    result[name]["equal_time"]["geometric_ratio"]<=.97
                    for name in ("topology","vs_A"))
    out = dict(seeds=seeds,variant=variant,data_sha256=settings[0],budget=budget,contrasts=result)
    if variant=="skip" and seeds==DISCOVERY:
        out["repeat_trigger"] = result["hier_effect"]["equal_tokens"]["geometric_ratio"]<=.97
    if variant=="skip" and seeds==REPEAT:
        out["confirmed"] = dict(hier_path=result["hier_effect"]["equal_tokens"]["meets_threshold"],
                                flat_path=result["flat_effect"]["equal_tokens"]["meets_threshold"],
                                hierarchy_over_flat_and_A=hierarchy)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--variant",choices=("skip","scale"),default="skip")
    parser.add_argument("--repeat",action="store_true")
    args = parser.parse_args()
    print(json.dumps(check(args.root,REPEAT if args.repeat else DISCOVERY,args.variant),
                     indent=2,allow_nan=False))

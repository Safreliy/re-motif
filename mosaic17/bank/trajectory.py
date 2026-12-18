"""python -m bank.trajectory runs > bank/trajectory.csv (from mosaic17).

Dev only. Match complete 2x2 blocks by seed at the primary LR and schedule.
Pooled rows use exp(mean paired log ratio) - 1, expressed as percent.
"""
import csv
import json
import math
import sys
from pathlib import Path

VARIANTS = ("narrow", "bank:narrow_gate", "bank:matrix", "bank:matrix_gate")
COLUMNS = ("narrow_gate_effect_pct", "matrix_gate_effect_pct",
           "matrix_vs_narrow_pct", "matrix_gate_vs_narrow_gate_pct",
           "gate_interaction_pct")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def blocks(root):
    grouped = {}
    for path in sorted(root.glob("*/result.json")):
        config = path.with_name("args.json")
        if not config.is_file():
            continue
        a = read(config)
        seed, variant = a.get("seed"), a.get("variant")
        if seed not in (170701,170702,170703) or variant not in VARIANTS:
            continue
        if (a["steps"],a["lr"],a["batch"],a["context"]) != (8192,.00075,16,512):
            continue
        if a.get("seconds") or a.get("stop_at"):
            continue
        block = grouped.setdefault(seed,{})
        if variant in block:
            raise ValueError(f"Ambiguous {variant} {seed}")
        block[variant] = path
    return {s:[b[v] for v in VARIANTS] for s,b in grouped.items() if len(b)==4}


def trajectory(root):
    runs = blocks(root)
    if not runs:
        raise ValueError("No complete 2x2 blocks")
    signature = None
    for step in range(1024,8193,1024):
        effects = []
        for seed, paths in sorted(runs.items()):
            losses = []
            for path in paths:
                final = read(path)
                dev = final["dev"] if step==8192 else read(path.with_name(f"dev_{step}.json"))
                docs = dev["docs"]
                key = (final["files"],[(d["doc_id"],d["tokens"]) for d in docs])
                if signature is None:
                    signature = key
                if key!=signature or len(docs)!=60 or sum(d["tokens"] for d in docs)!=321863:
                    raise ValueError(f"Inconsistent dev documents {path} {step}")
                losses.append(math.fsum(d["nll_sum"] for d in docs)/321863)
            n,g,m,h = losses
            effects.append([g-n,h-m,m-n,h-g,(h-m)-(g-n)])
            yield [step,seed,1,*[100*math.expm1(v) for v in effects[-1]]]
        yield [step,"pooled",len(effects),*[100*math.expm1(math.fsum(v)/len(v)) for v in zip(*effects)]]


if __name__=="__main__":
    writer = csv.writer(sys.stdout,lineterminator="\n")
    writer.writerow(["step","seed","pairs",*COLUMNS])
    writer.writerows(trajectory(Path(sys.argv[1])))

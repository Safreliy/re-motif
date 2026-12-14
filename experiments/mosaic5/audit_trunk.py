"""Cross-check intervention counts and hash equality at a15 generation two."""
from collections import defaultdict
from itertools import product
from pathlib import Path
import json
import sys

import numpy as np
import torch

from audit_splits import require
from audit_factory import generations


def audit(root, damage):
    groups = defaultdict(dict)
    for line in damage.read_text().splitlines():
        item = json.loads(line)
        key = item["id"]
        require(item["condition"] not in groups[key], key)
        require(sum(item["by_class"]) == item["correct"] and item["n"] == 750, key)
        groups[key][item["condition"]] = item
    require(len(groups) == 36, "damage inventory")
    methods = ["frequency", "trunk", "static"]
    out = {"sources": {}, "pairs": {}, "damage": {}}
    by_method = defaultdict(list)
    for b in range(3):
        jobs = [json.loads((root/f"s_{m}{b}.json").read_bytes()) for m in methods]
        for k in ("sampled_sha", "head_sha", "aug_sha"):
            require(len({j[k] for j in jobs}) == 1 and len(jobs[0][k]) == 64, k)
        left, right = (j["lineage"][1] for j in jobs[:2])
        require(left["before_sha"] == right["before_sha"] and left["before"] == right["before"],
                "different second-generation input")
        require(jobs[1]["first_step"] == 400 and jobs[1]["resume"] == f"a15/pre2_{b}.ckpt", "resume")
        out["sources"][b] = dict(common_before=left["before_sha"],
                                 trials=[generations(j["lineage"]) for j in jobs])
        for t, r in product(("c10", "c11"), range(3)):
            tag = f"{t}_100_{b}_{r}"
            logs = [json.loads((root/f"{m}_{tag}.json").read_bytes()) for m in methods]
            for k in ("sampled_sha", "head_sha", "aug_sha"):
                require(len({j[k] for j in logs}) == 1, k)
            out["pairs"][tag] = [j["correct"] for j in logs]
            for job in logs[:2]:
                key = job["id"]
                states = groups[key]
                require(states["base"]["correct"] == job["correct"], key)
                hard = torch.load(root/(key+".pt"), map_location="cpu", weights_only=True)["hard"]
                nested = [sum(child >= 16 for child, _, _ in p) for d in hard["defs"] for p in d]
                idx = np.asarray(hard["ids"])
                count = int(np.asarray([0]*16+nested)[idx].sum())
                row, weak = states["nested"], states["weak"]
                require(row["edits"] == weak["edits"] == count and row["slots"] == idx.size, key)
                if count:
                    require(abs(100*row["rms"]/count - row["rms_per_100"]) < 1e-7, key)
                    require(abs(100*weak["rms_vs_bypass"]/count - weak["weak_per_100"]) < 1e-7, key)
                by_method[job["method"]].append((count, idx.size, row["changed"], row["rms_per_100"],
                                                 weak["weak_per_100"], weak["changed_vs_bypass"]))
    for method, rows in by_method.items():
        counts, slots, changed, rms, weak, wchanged = zip(*rows)
        out["damage"][method] = dict(active=sum(x > 0 for x in counts), slots=sum(slots),
            nested=sum(counts), changed=sum(changed), n=len(rows)*750,
            rms_per100=float(np.mean([x for x in rms if x is not None])),
            weak_per100=float(np.mean([x for x in weak if x is not None])),
            changed_weak=sum(wchanged))
    return out


if __name__ == "__main__":
    print(json.dumps(audit(*map(Path, sys.argv[1:])), indent=2))

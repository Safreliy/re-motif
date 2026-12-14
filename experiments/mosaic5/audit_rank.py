"""Rank registered spatial pairs. Restrict to the same deterministic validation grid."""
from collections import defaultdict
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import json
import sys

import torch

from audit_grid import KEYS, load_grid, pair_summary, require
from audit_precision import lengths
from audit_splits import MANIFEST_SHA


@lru_cache(maxsize=128)
def payload(pt):
    source = json.loads(pt.with_suffix(".json").read_bytes())
    require(sha256(pt.read_bytes()).hexdigest() == source["pt_sha"], pt)
    obj = torch.load(pt, map_location="cpu", weights_only=True)
    spec = obj["hard"]
    require(spec["tasks"] == 10 and spec["spatial"], pt)
    # One map and one five-class head on transfer, not the 10 source heads.
    state = {k: v for k, v in obj["state"].items() if k.startswith("bank.")}
    state["head.weight"] = torch.empty(5, 4*spec["width"])
    state["head.bias"] = torch.empty(5)
    single = dict(spec, tasks=1, ids=spec["ids"][0])
    return lengths(dict(hard=single, state=state), "original32")


def audit(root, candidates):
    torch.set_num_threads(1)
    plans = defaultdict(list)
    for row in candidates:
        plans[row["plan"]].append(row)
    out = []
    for plan, entries in plans.items():
        meta = json.loads((root/(plan+".plan")).read_bytes())
        require(meta["splits"] == MANIFEST_SHA and meta["deterministic"], plan)
        methods = {m for row in entries for m in row["pair"]}
        grid = load_grid(root, plan, methods=methods)
        for row in entries:
            a, b = row["pair"]
            scores = pair_summary(grid, a, b)
            combined_bits = 0
            for method in (a, b):
                for k in KEYS:
                    j = grid[method][k]["job"]
                    require(not (j.get("fixed") or j.get("control") or j.get("probe")), method)
                    require(j["steps"] <= 512, "search limit")
                    shared, private = payload(root / j["source"])
                    combined_bits += shared+16*private
            out.append(dict(**row, **scores, mean_bits16=combined_bits/(16*2*len(KEYS)),
                            mean_fit_s=(scores["static"]["fit_s"]+scores["growth"]["fit_s"])/2))
    out.sort(key=lambda r: (-r["mean"], r["mean_bits16"], r["mean_fit_s"]))
    require(len({(r["plan"], *r["pair"]) for r in out}) == len(out), "duplicate")
    return out


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_bytes())),
                     indent=2, allow_nan=False))

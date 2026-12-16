"""Offline paired contrasts of already published sealed2 document totals."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

if __package__:
    from .c_pairs import MODELS, SEEDS, check, contrast
else:
    from c_pairs import MODELS, SEEDS, check, contrast


def results(root):
    transfer = json.loads((root/"transfers.json").read_bytes())
    freeze = "3e0db09d983a22a418e04ad771773edbbc843b05e3501fd942f3f9ed2e39f164"
    check(transfer["freeze_sha256"] == freeze and len(transfer["files"]) == 138, "freeze")
    data = {}
    ref = None
    for name, digest in transfer["files"].items():
        raw = (root/name/"sealed.jsonl").read_bytes()
        check(hashlib.sha256(raw).hexdigest() == digest, name)
        row = json.loads(raw)
        check(row["event"] == "sealed" and row["freeze_sha256"] == freeze, name)
        check(row["name"] == name and row["seed"] == int(name.split("_")[-1]), name)
        docs = row["docs"]
        key = (row["manifest_sha256"], [(d["id"], d["n_tokens"]) for d in docs])
        if ref is None:
            ref = key
            counts = np.array([d["n_tokens"] for d in docs])
            check(len(counts)==128 and sum(counts)==670806, "sealed2 lengths")
        check(ref == key and row["n_tokens"] == counts.sum(), name)
        sums = np.array([d["nll_sum"] for d in docs])
        check(math.isclose(math.fsum(sums), row["nll_sum"]), name)
        check(math.isclose(math.exp(sums.sum()/counts.sum()),row["ppl"]), name)
        data[name] = sums
    indices = np.random.default_rng(14007).integers(0,len(counts),size=(10000,len(counts)))
    output = {}
    for prefix in ("", "wall_", "large_"):
        seeds = SEEDS[:2] if prefix == "large_" else SEEDS
        models = [m for m in MODELS if not (prefix and m=="c_fixed")
                  and not (prefix=="large_" and m=="tied")]
        nll = {m: np.stack([data[f"{prefix}{m}_{s}"] for s in seeds]) for m in models}
        stats = {}
        for m,x in nll.items():
            stats[m] = dict(ppl=np.exp(x.sum(axis=1)/counts.sum()).tolist(),
                            geometric=math.exp(x.sum(axis=1).mean()/counts.sum()))
        pairs = {}
        for i,m in enumerate(models):
            if not m.startswith("c_"):
                continue
            for control in models[i+1:]:
                pairs[f"{m}_vs_{control}"] = contrast(nll[m]-nll[control],counts,indices)
        output[prefix.rstrip("_") or "tokens"] = dict(seeds=seeds, stats=stats, pairs=pairs)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    print(json.dumps(results(parser.parse_args().root), indent=2,allow_nan=False))

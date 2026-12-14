"""Compare a07 and a11 plus two exact reruns p02/p03. Do not pool them."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

from audit import check
from audit_splits import require, manifest


def compare(root, a, b, tasks, traced):
    p, q = root / a, root / b
    x, y = [torch.load(f.with_suffix(".pt"), map_location="cpu", weights_only=True)
            for f in (p, q)]
    require(x["config"] == y["config"], (a, b))
    require(x["hard"]["defs"] == y["hard"]["defs"], (a, b))
    u, v = [np.asarray(z["hard"]["ids"]) for z in (x, y)]
    delta = max(float((x["state"][k] - y["state"][k]).abs().max()) for k in x["state"])
    m, n = (json.loads(f.with_suffix(".json").read_bytes()) for f in (p, q))
    out = dict(map_changed=int((u != v).sum()), routes=u.size, max_state_difference=delta)
    if traced:
        for key in ("head_sha", "sampled_sha", "aug_sha"):
            require(m[key] == n[key], f"{a} {key}")
            if key != "aug_sha" or m.get("aug"):
                require(len(m[key]) == 64, key)
        out["paired_digests"] = True
    if m["method"] != "source":
        _, key1, _, pred1, _, _ = check(p.with_suffix(".npz"), tasks, "validation")
        _, key2, _, pred2, _, _ = check(q.with_suffix(".npz"), tasks, "validation")
        require(key1 == key2, a)
        l1, l2 = [np.load(f.with_suffix(".npz"))["logits"] for f in (p, q)]
        out.update(pred_changed=int((pred1 != pred2).sum()), n=len(pred1),
                   max_logit_difference=float(np.abs(l1-l2).max()),
                   correct_difference=m["correct"]-n["correct"])
    return out


def audit(root):
    torch.set_num_threads(1)
    tasks = manifest()["tasks"]
    out = {}
    for name, left, right in (("historical_growth", "a07/grow", "a11/frequency"),
                              ("historical_static", "a07/static", "a11/static"),
                              ("p02", "p02/freq0", "p02/freq1"),
                              ("p03", "p03/freq0", "p03/freq1")):
        traced = name.startswith("p")
        items = {}
        for bank in range(1 if traced else 2):
            src = [str(Path(label).parent/("s_"+Path(label).name+("" if traced else str(bank))))
                   for label in (left, right)]
            items[f"source{bank}"] = compare(root, *src, tasks, traced)
            for task in ("c10", "c11"):
                for r in range(1 if traced else 3):
                    suffix = f"_{task}_100_{bank}_{r}"
                    items[suffix[1:]] = compare(root, left+suffix, right+suffix, tasks, traced)
        out[name] = items
    return out


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), indent=2))

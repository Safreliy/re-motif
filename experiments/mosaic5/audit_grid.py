"""Check transfer grids and compute validation contrasts on identical cells only."""
from collections import defaultdict
from functools import lru_cache
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np

from audit import check
from audit_splits import require, manifest


KEYS = tuple(product(("c10", "c11"), range(3), range(3)))
BRANCHES = ("static", "frequency")


@lru_cache(maxsize=1)
def tasks():
    return manifest()["tasks"]


def load_grid(root, plan, methods=None, keys=KEYS):
    grid = defaultdict(dict)
    for file in sorted((Path(root)/plan).glob("*.npz")):
        log = json.loads(file.with_suffix(".json").read_bytes())
        if methods is not None and log["method"] not in methods:
            continue
        job, key, y, pred, out, pt = check(file, tasks(), "validation")
        require(job["k"] == 100 and key not in grid[job["method"]], file)
        with np.load(file, allow_pickle=False) as data:
            raw = data["logits"]
        if "logits_sha" in job:
            require(sha256(raw.tobytes()).hexdigest() == job["logits_sha"], file)
        logits = raw.astype(np.float64)
        ce = np.mean(np.logaddexp.reduce(logits, axis=1)-logits[np.arange(len(y)), y])
        if "ce" in job:
            require(abs(ce-job["ce"]) < 1e-5, f"CE {file}")
        grid[job["method"]][key] = dict(job=job, pred=pred, hit=out["hard"],
                                       count=int(out["hard"].sum()), path=file, saved=pt)
    if methods is not None:
        require(set(grid) == set(methods), f"{plan} methods: {sorted(grid)}")
    require(grid and all(set(cells) == set(keys) for cells in grid.values()), f"{plan} grid")
    return dict(grid)


def paired(*cells, head=True, samples=True, aug=True):
    fields = ["task", "support", "bank", "k", "split", "n"]
    if head:
        fields.append("head_sha")
    if samples:
        fields.append("sampled_sha")
    if aug:
        fields.append("aug_sha")
    for field in fields:
        digests = {cell["job"][field] for cell in cells}
        require(len(digests) == 1, f"{field}: {digests}")
        if field.endswith("_sha") and not (field == "aug_sha" and not cells[0]["job"].get("aug")):
            require(len(next(iter(digests))) == 64, field)


def score(cells, keys=KEYS):
    rows = [cells[k] for k in keys]
    correct = sum(c["count"] for c in rows)
    n = sum(len(c["pred"]) for c in rows)
    out = dict(hard=100*correct/n, correct=correct, n=n,
               fit_s=float(np.mean([c["job"]["fit_s"] for c in rows])))
    if all("train_acc" in c["job"] for c in rows):
        out["train"] = 100*float(np.mean([c["job"]["train_acc"] for c in rows]))
        out["gap"] = out["train"] - out["hard"]
    return out


def pair_summary(grid, base, growth, keys=KEYS):
    a, b = grid[base], grid[growth]
    for key in keys:
        paired(a[key], b[key])
        require(not a[key]["job"]["growth"] and b[key]["job"]["growth"], "growth flags")
        require(a[key]["job"]["spatial"] and b[key]["job"]["spatial"], "spatial flags")
        for k in ("steps", "images"):
            require(a[key]["job"][k] == b[key]["job"][k], "budget")
    static, grow = score(a, keys), score(b, keys)
    diff = np.array([b[k]["count"] - a[k]["count"] for k in keys])
    total = static["n"]
    task_parity = {}
    for t in sorted({k[0] for k in keys}):
        task_parity[t] = []
        for parity in (0, 1):
            indices = [i for i, k in enumerate(keys) if k[0] == t and k[1] % 2 == parity]
            task_parity[t].append(float(100*diff[indices].mean()/750) if indices else None)
    return dict(static=static, growth=grow, mean=(static["hard"]+grow["hard"])/2,
                delta=100*int(diff.sum())/total, delta_by_bank_parity=task_parity,
                changed=sum(int((a[k]["pred"] != b[k]["pred"]).sum()) for k in keys))

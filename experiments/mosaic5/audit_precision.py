"""Recompute all precision scores and payload lengths from a15 states and decisions."""
from collections import defaultdict
from pathlib import Path
import json
import sys

import numpy as np
import torch

from audit_grid import BRANCHES, load_grid, require


def lengths(obj, mode):
    spec = obj["hard"]
    ports = sum(map(len, spec["defs"]))
    ds = len(spec["defs"]) + ports*88
    addresses = (15+ports).bit_length()*np.asarray(spec["ids"]).size
    shared = 8*(8+(ds+7)//8)
    private = 8*(21+(addresses+7)//8)
    k = 8 if mode.endswith("8") else 16 if mode.endswith("16") else 32
    if k != 32:
        shared += 8
        private += 8
    for name, v in obj["state"].items():
        if not v.is_floating_point() or name == "routes":
            continue
        if name.startswith("bank."):
            shared += v.numel()*k + 32*(k == 8)
        else:
            require(name.startswith("head."), name)
            h = k if mode.startswith("all") else 32
            private += v.numel()*h + 32*(h == 8)
    return shared, private


def audit(root, folder):
    grid = load_grid(root, "a15", BRANCHES)
    data = json.loads((folder/"codec-precision.json").read_bytes())
    recorded = {(x["method"], x["task"], x["bank"], x["support"], x["mode"]): x for x in data["rows"]}
    totals = defaultdict(list)
    modes = ("original32", "bank16", "all16", "bank8", "all8", "noise32")
    with np.load(folder/"codec-precision.npz", allow_pickle=False) as raw:
        require(len(raw.files) == len(recorded) == len(data["rows"]) == 216, "grid")
        for m, cells in grid.items():
            for key, c in cells.items():
                obj = torch.load(c["path"].with_suffix(".pt"), map_location="cpu", weights_only=True)
                for mode in modes:
                    r = recorded[m, *key, mode]
                    pred = raw[c["job"]["id"]+"_"+mode]
                    require(pred.shape == (750,) and pred.min() >= 0 and pred.max() < 5, r)
                    correct = int((pred == np.repeat(np.arange(5), 150)).sum())
                    changed = int((pred != c["pred"]).sum())
                    require((correct, changed) == (r["correct"], r["changed"]), r)
                    shared, private = lengths(obj, mode)
                    require((shared, private) == (r["shared"], r["private"]), r)
                    totals[mode, m].append((correct, changed, shared, private))
    out = {}
    for (mode, m), rows in totals.items():
        hits, changes, shared, private = np.asarray(rows).T
        summary = data["summary"][mode][m]
        require(hits.sum() == summary["correct"] and changes.sum() == summary["changed"], mode)
        bits = {str(n):float((shared/n+private).mean()) for n in (1, 16, 100)}
        for n in bits:
            require(abs(bits[n]-summary["bits"][n]) < 1e-5, mode)
        out.setdefault(mode, {})[m] = dict(correct=int(hits.sum()), changed=int(changes.sum()), bits=bits)
    return out


if __name__ == "__main__":
    print(json.dumps(audit(*map(Path, sys.argv[1:])), indent=2))

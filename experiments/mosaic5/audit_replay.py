"""CPU replay for hard spatial pilots with fixed common banks, independent of trainer."""
import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from audit import check
from audit_splits import manifest, require
from data import read
from model import Mosaic


@lru_cache(maxsize=16)
def source(path):
    obj = torch.load(path, map_location="cpu", weights_only=True)
    require(obj["config"]["tasks"] == 10, path)
    return obj


def replay(path, root, tasks, images, labels):
    job, (task, _, _), y, pred, _, saved = check(path, tasks, "validation")
    require(saved, path)
    obj = torch.load(path.with_suffix(".pt"), map_location="cpu", weights_only=True)
    src = source(root / job["source"])
    for key, tensor in src["state"].items():
        if key.startswith("bank."):
            require(torch.equal(tensor, obj["state"][key]), f"unfrozen {key}")
    cfg = obj["config"]
    m = Mosaic(**cfg).set_map(obj["hard"])
    m.load_state_dict(obj["state"])
    m.eval()
    require(obj["hard"] == m.hard_map(), path)
    require(obj["hard"]["defs"] == src["hard"]["defs"], path)
    n = 16 + sum(map(len, src["hard"]["defs"]))
    prior = src["state"]["routes"].mean(0)[..., :n].argmax(-1)
    base = torch.tensor(obj["base"]["ids"]) if "base" in obj else prior
    # Argmax near ties can differ between a CUDA and a CPU reduction.
    chosen = torch.tensor(obj["hard"]["ids"])
    require(abs(float((base != chosen).float().mean())-job["changed"]) < 1e-6, path)
    with np.load(path, allow_pickle=False) as raw:
        train, val = raw["support_id"], raw["example_id"]
        expected = torch.tensor(raw["logits"])
    ids = np.concatenate((train, val))
    target = torch.tensor([tasks[task]["classes"].index(int(x)) for x in labels[ids, -1]])
    require(np.array_equal(target[len(train):], y), path)
    x = torch.tensor(images[ids]).float()/127.5 - 1
    with torch.no_grad():
        scores = torch.cat([m(batch) for batch in x.split(128)])
    fit, test = scores.split([len(train), len(val)])
    train_hit = int((fit.argmax(1) == target[:len(train)]).sum())
    if "train_acc" in job:
        require(abs(train_hit/len(train)-job["train_acc"]) < 1e-6, path)
    return dict(id=job["id"], plan=path.parent.name, train_correct=train_hit, train_n=len(train),
                n=len(val), changed=int((base != chosen).sum()),
                composite=int((chosen >= 16).sum()), routes=chosen.numel(),
                prior_mismatch=int((base != prior).sum()) if "base" in obj else None,
                pred_mismatch=int((test.argmax(1).numpy() != pred).sum()),
                max_logit_error=float((test-expected).abs().max()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("c100")
    parser.add_argument("root", type=Path)
    parser.add_argument("plans", nargs="+")
    args = parser.parse_args()
    torch.set_num_threads(2)
    tasks = manifest()["tasks"]
    imgs, labels = read(args.c100, "c100")
    rows = [replay(p, args.root, tasks, imgs["train"], labels) for name in args.plans
            for p in sorted((args.root/name).glob("*.npz"))]
    require(len(rows) > 0, "no pilot records")
    print(json.dumps(dict(torch=str(torch.__version__), rows=rows), indent=2))

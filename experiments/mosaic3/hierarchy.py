"""Assess binding of L1s inside L2. Uses only official train of source tasks 0..11."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

import data
from probe import fit


def rotate(library):
    before = library["defs"]
    after = before.clone()
    after[:, 1] = before[:, 1].roll(1, 0)
    unique = lambda d: int(torch.unique(d.flatten(1), dim=0).size(0))
    report = dict(changed=float((before != after).flatten(1).any(-1).float().mean()),
                  unique_before=unique(before), unique_after=unique(after),
                  old=before.tolist(), rotated=after.tolist())
    return dict(bank=library["bank"], defs=after), report


def image_sets(root, rep):
    sets = {}
    for key, tasks, split, shots in [("source",range(8),"train",None),
                                      ("support",range(8,12),"train",20),
                                      ("query",range(8,12),"val",None)]:
        sets[key] = set()
        for t in tasks:
            x, _, ids = data.load(root, "cifar", t, split, shots, rep)
            sets[key].update(hashlib.sha256(im.tobytes()).hexdigest() for im in x)
    overlap = {f"{a}-{b}":len(sets[a] & sets[b]) for a in sets for b in sets if a < b}
    if any(overlap.values()):
        raise ValueError(overlap)
    return overlap


def compact(summary):
    last = summary["trace"][-1]
    return dict(init=summary["init"], elapsed=summary["elapsed"], steps=summary["steps"],
                correct=[round(500*p) for p in last["acc"]],
                support_acc=last["train"])


def run(root, seed, method):
    lib, src = fit(root, method, seed, {}, None, 1000)
    other, report = rotate(lib)
    pairs = []
    for rep in range(3):
        base, shuffled = [compact(fit(root, method, seed, {}, table, 200, rep)[1])
                          for table in (lib, other)]
        assert base["init"] == shuffled["init"]
        pairs.append(dict(rep=rep, original=base, rotated=shuffled))
    return dict(method=method, seed=seed, source=compact(src), bank=lib["bank"].tolist(),
                definitions=report, pairs=pairs, torch=torch.__version__)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root")
    parser.add_argument("out", type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(110, 118)))
    parser.add_argument("--methods", nargs="+", default=["hl", "hf"])
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    for rep in range(3):
        print(rep, image_sets(args.root, rep), flush=True)
    for seed in args.seeds:
        for method in args.methods:
            dst = args.out/f"rotate-{method}-{seed}.json"
            if dst.exists():
                raise FileExistsError(dst)
            doc = run(args.root, seed, method)
            tmp = dst.with_suffix(".tmp")
            tmp.write_text(json.dumps(doc,separators=(",", ":"))+"\n")
            tmp.replace(dst)
            print(method, seed, doc["definitions"]["changed"], *(sum(
                sum(r[k]["correct"]) for r in doc["pairs"])/60 for k in ("original","rotated")), flush=True)


if __name__ == "__main__":
    main()

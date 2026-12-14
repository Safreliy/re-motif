"""Counterfactual placements on the exact 12 original proposals immediately before gen2."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

import data
from growth import grow
from model import Mosaic


def source(splits, archive):
    tasks = json.loads(splits.read_bytes())["tasks"]
    train = data.read(archive, "c100")[0]["train"]
    def balanced(split, count):
        rows = [[ids[:count] for ids in tasks[f"c{i:02d}"][split]] for i in range(10)]
        index = torch.tensor(rows).flatten(1)
        assert index.shape == (10, 5 * count)
        y = torch.arange(5).repeat_interleave(count).repeat(10, 1)
        return (torch.from_numpy(train[index.numpy()]).float().sub_(127.5).div_(127.5), y), index
    fit, fi = balanced("fit", 16)
    hold, hi = balanced("hold", 50)
    assert not set(fi.flatten().tolist()) & set(hi.flatten().tolist())
    return fit, hold, hashlib.sha256(fi.numpy().astype("<i8").tobytes()).hexdigest()


def pilot(root, old, fit, hold, digest, bank):
    ckpt = torch.load(root / f"s_late_frequency{bank}.pt", weights_only=True, map_location="cpu")
    model = Mosaic(**ckpt["config"]).set_map(ckpt["hard"])
    model.load_state_dict(ckpt["state"])
    model.eval()
    baseline = json.loads((old / f"s_late_frequency{bank}.json").read_bytes())["lineage"][1]
    assert not baseline["accepted"]
    for mode, seed in [("all", 1905), ("gradient", 1905), ("random", 1905),
                       ("random", 2905), ("random", 3905)]:
        log = grow(model, *hold, generation=2, placement=mode, guide=fit, placement_seed=seed,
                   audit=False, independent=True)
        assert len(log["trials"]) == len(baseline["trials"]) == 12
        for trial, ref in zip(log["trials"], baseline["trials"]):
            assert all(trial[k] == ref[k] for k in ("defs", "bits", "from_port", "start", "linked_port"))
            assert trial["eligible"] == ref["replacements"]
            if mode == "all":
                assert abs(trial["gain"] - ref["gain"]) < 1e-5
        assert model.hard_map() == ckpt["hard"]
        for trial in log["trials"]:
            trial.pop("locations")
        yield dict(bank=bank, fit_sha=digest, **log)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("old", type=Path)
    p.add_argument("splits", type=Path)
    p.add_argument("archive", type=Path)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--banks", type=int, nargs="+", default=[0, 1, 2])
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    fit, hold, digest = source(args.splits, args.archive)
    for bank in args.banks:
        for row in pilot(args.root, args.old, fit, hold, digest, bank):
            print(json.dumps(row, allow_nan=False, separators=(",", ":")), flush=True)

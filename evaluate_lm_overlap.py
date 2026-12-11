"""Re-evaluate final checkpoints, preserving inputs and excluding overlap targets."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from lm_models import build_model
from train_lm import loss

MASK_SHA = "05b899eb27119ea256b09e08eb7b27eddda48fb970c24a3fd95fdb6e439010cf"


def target_masks(mask, start, count, pad):
    # Target for input at i is byte i+1. Never count padding as a matched byte.
    removed = mask[start + 1:start + count + 1]
    if len(removed) != count:
        raise ValueError("mask length mismatch")
    return F.pad(~removed, (0, pad), value=False), F.pad(removed, (0, pad), value=False)


@torch.no_grad()
def evaluate_masked(model, test, mask, cfg):
    model.eval()
    t = cfg["context"]
    stride = cfg["batch"] * t
    sums = torch.zeros(2, dtype=torch.float64, device=test.device)
    for start in range(0, len(test) - 1, stride):
        data = test[start:start + stride + 1].long()
        pad = (1 - data.numel()) % t
        x = F.pad(data[:-1], (0, pad)).view(-1, t)
        y = F.pad(data[1:], (0, pad), value=-100)
        # The mask is applied only after a full, unchanged forward pass.
        losses = loss(model, x, y, "none").double()
        kept, excluded = target_masks(mask, start, len(data) - 1, pad)
        sums[0] += (losses * kept).sum()
        sums[1] += (losses * excluded).sum()
    total = len(test) - 1
    removed = int(mask[1:].sum())
    good, bad = sums.tolist()
    return dict(kept_targets=total - removed, excluded_targets=removed,
                kept_bpb=good / ((total - removed) * math.log(2)),
                excluded_bpb=bad / (removed * math.log(2)),
                full_bpb=(good + bad) / (total * math.log(2)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--mask", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data_large_clean"))
    args = parser.parse_args()
    manifest = json.loads((args.run / "manifest.json").read_bytes())
    cfg = manifest["config"]
    raw = bytearray((args.data / "test.bin").read_bytes())
    overlap = bytearray(args.mask.read_bytes())
    if hashlib.sha256(raw).hexdigest() != manifest["corpus"]["splits"]["test"]["sha256"]:
        raise ValueError("test SHA-256 mismatch")
    if hashlib.sha256(overlap).hexdigest() != MASK_SHA or len(overlap) != len(raw):
        raise ValueError("unexpected overlap mask")
    device = "cuda" if manifest["precision"] == "bf16 autocast" else "cpu"
    test = torch.frombuffer(raw, dtype=torch.uint8).to(device)
    mask = torch.frombuffer(overlap, dtype=torch.uint8).to(device).bool()
    models = {}
    for name in cfg["variants"]:
        model = build_model(name, 256, cfg["context"]).to(device)
        checkpoint = args.run / f"{name}.pt"
        model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
        row = evaluate_masked(model, test, mask, cfg)
        original = json.loads((args.run / f"{name}.json").read_bytes())
        row["recorded_bpb"] = original["test"]["bpb"]
        row["checkpoint_sha256"] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        if not math.isclose(row["full_bpb"], row["recorded_bpb"], abs_tol=1e-5):
            raise ValueError(f"{name} full BPB differs from original measurement")
        models[name] = row
    result = dict(seed=cfg["seed"], mask_sha256=MASK_SHA, models=models)
    (args.run / "overlap.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

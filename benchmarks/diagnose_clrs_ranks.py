"""Inspect predicted key ranks on quickselect source validation trajectories."""

import argparse
import json
from pathlib import Path

import torch

from .clrs import NodeProcessor
from .run_clrs_validation import config
from .staged import staged_placement


def diagnose(cache, runs):
    torch.set_num_threads(1)
    x, y = torch.load(cache, weights_only=True, map_location="cpu")["val"]["quickselect"]
    x, y = x[:128], y[:128]
    settings = config()
    keys = x[:, :, 0]
    ranks = keys.argsort(dim=1).argsort(dim=1)
    target_rank = ranks.gather(1, y.argmax(-1, keepdim=True)).squeeze(1)
    result = {}
    for variant in settings["variants"]:
        result[variant] = []
        for seed in settings["seeds"]:
            model = NodeProcessor(variant, iterations=settings["iterations"], staged=True)
            checkpoint = Path(runs) / f"{variant}-{seed}" / "checkpoint.pt"
            model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu")["model"])
            graph = staged_placement(121, closed=variant == "closed")
            with torch.no_grad():
                boundary = model.initial_boundary(graph)
                scores = torch.cat([model(batch, graph, boundary) for batch in x.split(64)])
            if not torch.isfinite(scores).all():
                raise FloatingPointError(variant)
            prediction_rank = ranks.gather(1, scores.argmax(-1, keepdim=True)).squeeze(1)
            result[variant].append({
                "seed": seed, "prediction_rank_counts": prediction_rank.bincount(minlength=16).tolist(),
                "target_rank_counts": target_rank.bincount(minlength=16).tolist(),
            })
    return {
        "scope": "exploratory diagnostic on the first 128 official quickselect validation rows before adaptation",
        "rank_zero_is_smallest_key": True,
        "variants": result,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--runs", required=True)
    args = parser.parse_args()
    print(json.dumps(diagnose(args.cache, args.runs), indent=2))

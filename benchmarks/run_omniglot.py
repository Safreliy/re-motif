"""Train and evaluate the fixed 5-way 5-shot Omniglot subprotocol."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import resource
import subprocess
import time

import torch
from torch.nn import functional as F

from nsgraph import training

from .models import VARIANTS, accounting, make_model, placement
from .staged import MANIFEST, make_staged_model, manifest, staged_placement
from .vision import RESOLUTION, WAY, load_omniglot, make_episode

CHECKPOINTS = (0, 1, 5, 10, 20)
TRAIN_GRAPHS = (11, 12, 13, 14)
VALID_GRAPHS = (21, 22)
TEST_GRAPHS = (31, 32)
TRAIN_EPISODES = 310
VALID_EPISODES = 320
TEST_EPISODES = 330


def load_episode(groups, split_seed, episode_id, graph_id, variant, device, placement_builder):
    *tensors, metadata = make_episode(groups, split_seed, episode_id)
    graph = placement_builder(graph_id, closed=variant == "closed")
    return training.Episode(*(x.to(device) for x in tensors), graph), metadata


def evaluate(model, episode, inner_lr):
    if model is None:
        prototypes = episode.support_y.T @ episode.support_x / episode.support_y.sum(dim=0)[:, None]
        logits = -torch.cdist(episode.query_x, prototypes).square()
    else:
        with torch.no_grad():
            boundary = model.initial_boundary(episode.placement)
    rows = []
    for step in range(CHECKPOINTS[-1] + 1):
        if step and model is not None:
            boundary = {name: value.detach().requires_grad_() for name, value in boundary.items()}
            boundary = training._support_step(model, episode, boundary, inner_lr, create_graph=False)
        if step in CHECKPOINTS:
            with torch.no_grad():
                if model is not None:
                    logits = model(episode.query_x, episode.placement, boundary)
                labels = episode.query_y.argmax(dim=1)
                error = (logits.argmax(dim=1) != labels).double().mean().item()
                loss = F.cross_entropy(logits, labels).item()
                if not math.isfinite(loss):
                    raise FloatingPointError("Nonfinite query loss")
                rows.append((step, error, loss))
    return rows


def run(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    config = vars(args).copy()
    config["git_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    config["torch"] = str(torch.__version__)
    config["protocol_sha256"] = hashlib.sha256(Path(__file__).with_name("protocol.json").read_bytes()).hexdigest()
    placement_builder, model_builder = placement, make_model
    graph_ids = {"train": TRAIN_GRAPHS, "valid": VALID_GRAPHS, "test": TEST_GRAPHS}
    if args.design == "staged":
        spec = manifest()
        config["main_manifest_sha256"] = hashlib.sha256(MANIFEST.read_bytes()).hexdigest()
        if any(config[key] != value for key, value in spec["configuration"].items()):
            raise ValueError("Run configuration differs from the frozen Omniglot manifest")
        if args.seed not in spec["seeds"] or args.variant not in spec["selection"]["report_all"]:
            raise ValueError("Seed or variant is outside the frozen Omniglot comparison")
        graph_ids = {group: family["ids"] for group, family in spec["placement_families"].items()}
        placement_builder, model_builder = staged_placement, make_staged_model
    if args.split == "test":
        if args.design != "staged" or not args.gate_file or not args.checkpoint:
            raise ValueError("Test requires the staged design, a gate authorization, and a validation checkpoint")
        authorization = json.loads(Path(args.gate_file).read_text())
        if (authorization.get("level1_gate") != "passed"
                or authorization.get("main_manifest_sha256") != config["main_manifest_sha256"]):
            raise PermissionError("External test gate does not authorize this manifest")
    model = None if args.variant == "prototype" else model_builder(args.variant, RESOLUTION**2, WAY).to(args.device)
    if args.split == "test":
        state = torch.load(args.checkpoint, map_location=args.device, weights_only=True)
        if state["config"]["split"] != "valid":
            raise ValueError("Expected a validation checkpoint")
        for field in ("variant", "seed", "updates", "inner_steps", "inner_lr", "outer_lr", "gradient",
                      "protocol_sha256", "main_manifest_sha256", "design"):
            if state["config"][field] != config[field]:
                raise ValueError(f"Test configuration differs from frozen checkpoint in {field}")
        if model is not None:
            model.load_state_dict(state["model"])
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    started = time.perf_counter()
    train_seconds = 0.0
    if args.split == "valid" and model is not None:
        train = load_omniglot(args.data, "train")
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.outer_lr)
        train_start = time.perf_counter()
        with (out / "train.csv").open("w") as log:
            writer = csv.writer(log)
            writer.writerow(["update", "query_mse", "elapsed_seconds", "episode_seed", "graph_id"])
            for update in range(args.updates):
                graph_id = graph_ids['train'][update % len(graph_ids['train'])]
                seed = TRAIN_EPISODES + args.seed * 1000
                episode, _ = load_episode(train, seed, update, graph_id, args.variant, args.device, placement_builder)
                loss = training.train_step(model, optimizer, [episode], steps=args.inner_steps,
                                           lr=args.inner_lr, mode=args.gradient)
                if not math.isfinite(loss):
                    raise FloatingPointError("Nonfinite training loss")
                writer.writerow([update, loss, time.perf_counter() - train_start, seed, graph_id])
        train_seconds = time.perf_counter() - train_start
    if args.split == "valid":
        torch.save({"config": config, "model": model.state_dict() if model is not None else {}},
                   out / "checkpoint.pt")
    groups = load_omniglot(args.data, args.split, allow_test=args.split == "test")
    graphs = graph_ids[args.split]
    split_seed = VALID_EPISODES if args.split == "valid" else TEST_EPISODES
    with (out / "episodes.jsonl").open("w") as log:
        for index in range(args.episodes):
            graph_id = graphs[index % len(graphs)]
            episode, metadata = load_episode(groups, split_seed, index, graph_id, args.variant, args.device, placement_builder)
            rows = evaluate(model, episode, args.inner_lr)
            auc = sum((a[1] + b[1]) * (math.log1p(b[0]) - math.log1p(a[0])) / 2
                      for a, b in zip(rows, rows[1:])) / math.log(21)
            log.write(json.dumps({"episode_id": index, "graph_id": graph_id, **metadata,
                                  "classification_error_auc": auc, "steps_error_ce": rows}) + "\n")
    counts = accounting(model, episode.placement) if model is not None else {"prior_total": 0, "adaptation": 0}
    train_calls = args.updates * (1 + args.inner_steps) if args.split == "valid" and model is not None else 0
    counts.update(wall_seconds=time.perf_counter() - started, training_seconds=train_seconds,
                  peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  training_query_forwards=train_calls // (args.inner_steps + 1),
                  training_support_forwards=train_calls // (args.inner_steps + 1) * args.inner_steps,
                  evaluation_model_forwards=args.episodes * (20 + len(CHECKPOINTS)) if model is not None else 0,
                  feature_encoder_parameters=0)
    affine_macs = counts.get("affine_macs_per_example", 0)
    counts["training_forward_affine_macs"] = (counts["training_query_forwards"] * len(episode.query_x)
                                               + counts["training_support_forwards"] * len(episode.support_x)) * affine_macs
    (out / "resources.json").write_text(json.dumps(counts, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("data", "output"):
        parser.add_argument(f"--{argument}", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    parser.add_argument("--split", choices=("valid", "test"), default="valid")
    parser.add_argument("--checkpoint")
    parser.add_argument("--design", choices=("pilot", "staged"), default="pilot")
    parser.add_argument("--gate-file")
    parser.add_argument("--updates", type=int, default=300)
    parser.add_argument("--episodes", type=int, default=60)
    parser.add_argument("--inner-steps", type=int, default=3)
    parser.add_argument("--inner-lr", type=float, default=0.5)
    parser.add_argument("--outer-lr", type=float, default=0.002)
    parser.add_argument("--gradient", choices=("full", "first_order"), default="full")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    if min(args.updates, args.episodes, args.threads, args.inner_steps) < 1:
        parser.error("Updates, episodes, threads and inner steps must be positive")
    run(args)


if __name__ == "__main__":
    main()

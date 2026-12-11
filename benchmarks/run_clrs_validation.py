"""Train on two compatible CLRS source algorithms and report two validation protocols."""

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

from nsgraph import training

from .clrs import NodeProcessor, meta_episode, official_batches
from .staged import MANIFEST as PLACEMENT_MANIFEST, staged_placement

MANIFEST = Path(__file__).with_name("clrs_validation.json")


def config():
    return json.loads(MANIFEST.read_text())


def load_sources(folder, split):
    if split not in {"train", "val"}:
        raise ValueError("This runner only loads source training and validation data")
    sources = {}
    for algorithm in config()["source_algorithms"]:
        pairs = list(official_batches(folder, algorithm, split, 64))
        sources[algorithm] = tuple(torch.cat(columns) for columns in zip(*pairs, strict=True))
    return sources


def cache_sources(folder, cache):
    """Materialize only allowed source-task TFDS tensors for repeatable CPU-only runs."""
    destination = Path(cache)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(destination)
    data = {partition: load_sources(folder, partition) for partition in ("train", "val")}
    torch.save(data, destination)


def train(model, optimizer, sources, seed, graph, updates, output):
    settings = config()
    train_cfg = settings["outer_train"]
    graph_ids = settings["train_graphs"]
    algorithms = tuple(sources)
    with output.open("w") as handle:
        csvout = csv.writer(handle)
        csvout.writerow(["update", "algorithm", "graph_id", "query_mse", "elapsed_seconds"])
        start = time.perf_counter()
        for update in range(updates):
            algorithm = algorithms[(update // len(graph_ids) + update + seed) % len(algorithms)]
            graph_id = graph_ids[update % len(graph_ids)]
            episode, _ = meta_episode([sources[algorithm]], graph(graph_id),
                                      episode_id=update, seed=10000 * seed,
                                      support=train_cfg["support"], query=train_cfg["query"])
            loss = training.train_step(model, optimizer, [episode], steps=train_cfg["inner_steps"],
                                       lr=train_cfg["inner_lr"], mode=train_cfg["gradient"])
            if not math.isfinite(loss):
                raise FloatingPointError(f"Nonfinite update {update} in seed {seed}")
            csvout.writerow([update, algorithm, graph_id, loss, time.perf_counter() - start])
    return time.perf_counter() - start


def official_accuracy(model, sources, graph, spec=None):
    spec = config()["official_validation"] if spec is None else spec
    with torch.no_grad():
        placement = graph(spec["graph"])
        boundary = model.initial_boundary(placement)
        for algorithm, (x, target) in sources.items():
            correct = []
            for x_batch, y_batch in zip(x.split(spec["batch_size"]), target.split(spec["batch_size"]), strict=True):
                logits = model(x_batch, placement, boundary)
                if not torch.isfinite(logits).all():
                    raise FloatingPointError(f"Nonfinite official scores for {algorithm}")
                correct.extend((logits.argmax(-1) == y_batch.argmax(-1)).tolist())
            yield {"algorithm": algorithm, "correct": sum(correct), "count": len(correct),
                   "accuracy": sum(correct) / len(correct), "correct_by_trajectory": correct}


def custom_curve(model, episode, lr, steps):
    with torch.no_grad():
        boundary = model.initial_boundary(episode.placement)
    rows = []
    for step in range(steps[-1] + 1):
        if step:
            boundary = {name: value.detach().requires_grad_() for name, value in boundary.items()}
            boundary = training._support_step(model, episode, boundary, lr, create_graph=False)
        if step in steps:
            with torch.no_grad():
                scores = model(episode.query_x, episode.placement, boundary)
                if not torch.isfinite(scores).all():
                    raise FloatingPointError(f"Nonfinite adaptation scores at step {step}")
                correct = (scores.argmax(-1) == episode.query_y.argmax(-1)).sum().item()
                rows.append((step, 1 - correct / len(episode.query_y)))
    auc = sum((a[1] + b[1]) * (math.log1p(b[0]) - math.log1p(a[0])) / 2
              for a, b in zip(rows, rows[1:])) / math.log1p(steps[-1])
    return rows, auc


def custom_adaptation(model, sources, graph, spec=None):
    settings = config()
    spec = settings["custom_validation"] if spec is None else spec
    for algorithm, data in sources.items():
        for index in range(spec["episodes_per_algorithm"]):
            graph_id = spec["graphs"][index % len(spec["graphs"])]
            episode, ids = meta_episode([data], graph(graph_id), episode_id=index,
                                       seed=spec["seed"], support=spec["support"], query=spec["query"])
            curve, auc = custom_curve(model, episode, settings["outer_train"]["inner_lr"], spec["checkpoints"])
            yield {"algorithm": algorithm, "episode": index, "graph_id": graph_id,
                   "curve": curve, "error_auc": auc, **ids}


def run(args):
    config_data = config()
    if args.seed not in config_data["seeds"] or args.variant not in config_data["variants"]:
        raise ValueError("Unregistered seed or variant")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    with Path(args.cache).open("rb") as stream:
        cache_digest = hashlib.file_digest(stream, "sha256").hexdigest()
    metadata = {
        "source_cache_sha256": cache_digest,
        "seed": args.seed, "variant": args.variant, "device": "cpu", "stage": "validation",
        "manifest_sha256": hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
        "placement_manifest_sha256": hashlib.sha256(PLACEMENT_MANIFEST.read_bytes()).hexdigest(),
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "torch": str(torch.__version__),
    }
    output = Path(args.output)
    output.mkdir(parents=True)
    (output / "config.json").write_text(json.dumps(metadata, indent=2) + "\n")
    start = time.perf_counter()
    sources = torch.load(args.cache, weights_only=True, map_location="cpu")
    for split, count in (("train", 1000), ("val", 2048)):
        if set(sources[split]) != set(config_data["source_algorithms"]):
            raise ValueError(f"Unexpected source algorithms in {split}")
        if any(x.shape != (count, 16, 4) or y.shape != (count, 16) for x, y in sources[split].values()):
            raise ValueError(f"Unexpected source data shapes in {split}")
    model = NodeProcessor(args.variant, iterations=config_data["iterations"], staged=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config_data["outer_train"]["outer_lr"])

    def graph(graph_id):
        return staged_placement(graph_id, closed=args.variant == "closed")

    updates = config_data["outer_train"]["updates"]
    train_seconds = train(model, optimizer, sources["train"], args.seed, graph, updates, output / "train.csv")
    torch.save({"config": metadata, "model": model.state_dict()}, output / "checkpoint.pt")
    official = tuple(official_accuracy(model, sources["val"], graph))
    custom = tuple(custom_adaptation(model, sources["val"], graph))
    for name, rows in (("official_val", official), ("custom_val", custom)):
        (output / (name + ".jsonl")).write_text("".join(json.dumps(row) + "\n" for row in rows))
    counts = model.accounting(graph(121), 16)
    train_cfg = config_data["outer_train"]
    counts.update(training_seconds=train_seconds, wall_seconds=time.perf_counter() - start,
                  peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  training_forward_trajectories=updates * (train_cfg["inner_steps"] * train_cfg["support"] + train_cfg["query"]),
                  official_eval_forward_trajectories=sum(row["count"] for row in official),
                  custom_eval_forward_trajectories=len(custom) * (20 * len(custom[0]["support_ids"])
                                                            + 5 * len(custom[0]["query_ids"])))
    counts["training_forward_affine_macs"] = counts["affine_macs_per_trajectory"] * counts["training_forward_trajectories"]
    (output / "resources.json").write_text(json.dumps(counts, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_subparsers(dest="action", required=True)
    exporter = action.add_parser("cache")
    exporter.add_argument("--folder", required=True)
    exporter.add_argument("--cache", required=True)
    runner = action.add_parser("run")
    runner.add_argument("--cache", required=True)
    runner.add_argument("--output", required=True)
    runner.add_argument("--seed", required=True, type=int)
    runner.add_argument("--variant", required=True)
    args = parser.parse_args()
    if args.action == "cache":
        cache_sources(args.folder, args.cache)
    else:
        run(args)


if __name__ == "__main__":
    main()

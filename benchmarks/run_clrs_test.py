"""Run only the preauthorized CLRS official source and custom held-out endpoints."""

import argparse
import hashlib
import json
from pathlib import Path
import resource
import subprocess
import time

import torch

from .clrs import NodeProcessor, official_batches
from .run_clrs_validation import MANIFEST, config, custom_adaptation, official_accuracy
from .staged import MANIFEST as PLACEMENT_MANIFEST, staged_placement

FREEZE = Path(__file__).with_name("clrs_test_freeze.json")


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def frozen(root):
    spec = json.loads(FREEZE.read_text())
    if spec["authorization"] != "Conductor notice #101" or spec["level1_gate"] != "passed":
        raise PermissionError("Missing CLRS held-out authorization")
    expected = {
        "source_manifest_sha256": digest(MANIFEST),
        "placement_manifest_sha256": digest(PLACEMENT_MANIFEST),
        "validation_summary_sha256": digest(root / "summary.json"),
    }
    if any(spec[name] != actual for name, actual in expected.items()):
        raise ValueError("Frozen validation or design fingerprint differs")
    return spec


def check_checkpoint(root, spec, variant, seed):
    identifier = f"{variant}-{seed}"
    path = root / identifier / "checkpoint.pt"
    if digest(path) != spec["checkpoints_sha256"][identifier]:
        raise ValueError(f"Checkpoint differs from validation freeze: {identifier}")
    return path


def load_data(folder, algorithms, split):
    return {
        algorithm: tuple(torch.cat(columns) for columns in zip(
            *official_batches(folder, algorithm, split, 64, allow_test=split == "test"), strict=True))
        for algorithm in algorithms
    }


def cache(args):
    destination = Path(args.cache)
    if destination.exists():
        raise FileExistsError(destination)
    root = Path(args.checkpoint_root)
    spec = frozen(root)
    for variant in config()["variants"]:
        for seed in config()["seeds"]:
            check_checkpoint(root, spec, variant, seed)
    official = spec["official_source_test"]
    custom = spec["custom_held_out_algorithm"]
    data = {
        "official": load_data(args.folder, official["algorithms"], official["split"]),
        "custom": load_data(args.folder, custom["algorithms"], custom["split"]),
        "freeze_sha256": digest(FREEZE),
    }
    torch.save(data, destination)


def run(args):
    root = Path(args.checkpoint_root)
    spec = frozen(root)
    path = check_checkpoint(root, spec, args.variant, args.seed)
    torch.set_num_threads(1)
    state = torch.load(path, map_location="cpu", weights_only=True)
    if (state["config"]["stage"], state["config"]["variant"], state["config"]["seed"]) != (
            "validation", args.variant, args.seed):
        raise ValueError("Expected paired validation checkpoint")
    model = NodeProcessor(args.variant, iterations=config()["iterations"], staged=True)
    model.load_state_dict(state["model"])
    data = torch.load(args.cache, weights_only=True, map_location="cpu")
    if data.pop("freeze_sha256") != digest(FREEZE):
        raise ValueError("Held-out data cache differs from the frozen protocol")
    report_specs = {"official": spec["official_source_test"], "custom": spec["custom_held_out_algorithm"]}
    for label, cfg in report_specs.items():
        if set(data[label]) != set(cfg["algorithms"]):
            raise ValueError(f"Unexpected algorithms for {label}")
        count, length = cfg["trajectories_per_algorithm"], cfg["length"]
        if any(x.shape != (count, length, 4) or y.shape != (count, length)
               for x, y in data[label].values()):
            raise ValueError(f"Unexpected trajectory shape for {label}")

    def graph(graph_id):
        return staged_placement(graph_id, closed=args.variant == "closed")

    output = Path(args.output)
    output.mkdir(parents=True)
    start = time.perf_counter()
    official = tuple(official_accuracy(model, data["official"], graph, report_specs["official"]))
    custom = tuple(custom_adaptation(model, data["custom"], graph, report_specs["custom"]))
    for name, rows in (("official_test", official), ("custom_test", custom)):
        (output / (name + ".jsonl")).write_text("".join(json.dumps(row) + "\n" for row in rows))
    metadata = {
        "seed": args.seed, "variant": args.variant, "device": "cpu", "stage": "test",
        "manifest_sha256": digest(FREEZE), "placement_manifest_sha256": digest(PLACEMENT_MANIFEST),
        "source_cache_sha256": digest(args.cache), "checkpoint_sha256": digest(path),
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    }
    (output / "config.json").write_text(json.dumps(metadata, indent=2) + "\n")
    counts = model.accounting(graph(report_specs["official"]["graph"]), report_specs["official"]["length"])
    official_forwards = sum(row["count"] for row in official)
    custom_forwards = sum(20 * len(row["support_ids"]) + 5 * len(row["query_ids"]) for row in custom)
    counts.update(
        training_seconds=0, training_forward_affine_macs=0, wall_seconds=time.perf_counter() - start,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        official_eval_forward_trajectories=official_forwards,
        custom_eval_forward_trajectories=custom_forwards,
        evaluation_forward_affine_macs=(
            official_forwards * counts["affine_macs_per_trajectory"]
            + custom_forwards * model.accounting(graph(report_specs["custom"]["graphs"][0]), report_specs["custom"]["length"])["affine_macs_per_trajectory"]
        ),
    )
    (output / "resources.json").write_text(json.dumps(counts, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    exporter = modes.add_parser("cache")
    exporter.add_argument("--folder", required=True)
    runner = modes.add_parser("run")
    runner.add_argument("--variant", required=True)
    runner.add_argument("--seed", required=True, type=int)
    runner.add_argument("--output", required=True)
    for mode in (exporter, runner):
        mode.add_argument("--checkpoint-root", required=True, type=Path)
        mode.add_argument("--cache", required=True)
    args = parser.parse_args()
    (cache if args.mode == "cache" else run)(args)


if __name__ == "__main__":
    main()

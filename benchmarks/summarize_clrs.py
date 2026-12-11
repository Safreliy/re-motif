"""Summarize separately paired CLRS validation protocols, by source algorithm."""

import argparse
import json
from pathlib import Path

import numpy as np

from .run_clrs_validation import config


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def paired_interval(a, b, *, draws=4000):
    """Crossed bootstrap over paired seeds and shared trajectories or episodes."""
    differences = a - b
    seed_count, item_count = differences.shape
    random = np.random.default_rng(742)
    estimates = []
    for _ in range(draws // 100):
        seed = random.integers(seed_count, size=(100, seed_count, 1))
        item = random.integers(item_count, size=(100, 1, item_count))
        estimates.extend(differences[seed, item].mean(axis=(1, 2)))
    return np.quantile(estimates, [0.025, 0.975]).tolist()


def summarize(root, freeze=None):
    settings = config()
    variants = settings["variants"]
    split = "val" if freeze is None else "test"
    stage = "validation" if freeze is None else "test"
    official_spec = settings["official_validation"] if freeze is None else freeze["official_source_test"]
    custom_spec = settings["custom_validation"] if freeze is None else freeze["custom_held_out_algorithm"]
    official_algorithms = official_spec.get("algorithms", settings["source_algorithms"])
    custom_algorithms = custom_spec.get("algorithms", settings["source_algorithms"])
    runs = {
        (variant, seed): Path(root) / f"{variant}-{seed}"
        for seed in settings["seeds"] for variant in variants
    }
    fingerprints = set()
    official = {algo: {v: [] for v in variants} for algo in official_algorithms}
    custom = {algo: {v: [] for v in variants} for algo in custom_algorithms}
    situations = {}
    compute = {variant: [] for variant in variants}
    for (variant, seed), run in runs.items():
        context = json.loads((run / "config.json").read_text())
        if (context["variant"], context["seed"], context["stage"]) != (variant, seed, stage):
            raise ValueError(f"Incorrect configuration in {run}")
        fingerprints.add(tuple(context[k] for k in ("manifest_sha256", "placement_manifest_sha256", "source_cache_sha256")))
        compute[variant].append(json.loads((run / "resources.json").read_text()))
        official_rows = rows(run / f"official_{split}.jsonl")
        custom_rows = rows(run / f"custom_{split}.jsonl")
        for algo in official_algorithms:
            record, = [r for r in official_rows if r["algorithm"] == algo]
            vector = record["correct_by_trajectory"]
            if len(vector) != official_spec["trajectories_per_algorithm"]:
                raise ValueError(f"Incomplete official val trajectories in {run}")
            official[algo][variant].append(vector)
        for algo in custom_algorithms:
            records = [r for r in custom_rows if r["algorithm"] == algo]
            if len(records) != custom_spec["episodes_per_algorithm"]:
                raise ValueError(f"Incomplete custom val episodes in {run}")
            pairing = [(r["episode"], r["graph_id"], r["support_ids"], r["query_ids"]) for r in records]
            if pairing != situations.setdefault(algo, pairing):
                raise ValueError(f"Unpaired custom val episodes in {run}")
            if any(set(r["support_ids"]) & set(r["query_ids"]) for r in records):
                raise ValueError(f"Support/query collision in {run}")
            custom[algo][variant].append([r["error_auc"] for r in records])
    if len(fingerprints) != 1:
        raise ValueError("Mixed manifests or source data caches across runs")
    reports = {}
    custom_label = "custom_source_val_error_auc" if freeze is None else "custom_held_out_algorithm_error_auc"
    for label, outcome in ((f"official_source_{split}_accuracy", official), (custom_label, custom)):
        reports[label] = {}
        for algo, methods in outcome.items():
            coherent = np.asarray(methods["coherent"], dtype=float)
            reports[label][algo] = {}
            for variant, data in methods.items():
                values = np.asarray(data, dtype=float)
                reports[label][algo][variant] = {
                    "mean": float(values.mean()), "by_seed": values.mean(axis=1).tolist(),
                    "coherent_minus_variant": float((coherent - values).mean()),
                    "paired_ci95": paired_interval(coherent, values) if variant != "coherent" else [0, 0],
                }
    reports["resource_usage"] = {
        variant: {
            "unique_parameters": data[0]["prior_total"], "active_adaptation_parameters": data[0]["adaptation"],
            "forward_affine_macs_per_trajectory": data[0]["affine_macs_per_trajectory"],
            "sum_training_forward_affine_macs": sum(d["training_forward_affine_macs"] for d in data),
            "sum_evaluation_forward_affine_macs": sum(d.get("evaluation_forward_affine_macs", 0) for d in data),
            "sum_training_seconds": sum(d["training_seconds"] for d in data),
            "sum_run_seconds": sum(d["wall_seconds"] for d in data),
            "max_peak_rss_kib": max(d["peak_rss_kib"] for d in data),
        }
        for variant, data in compute.items()
    }
    return reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs")
    parser.add_argument("--freeze", type=Path)
    args = parser.parse_args()
    freeze = json.loads(args.freeze.read_text()) if args.freeze else None
    print(json.dumps(summarize(args.runs, freeze), indent=2))

"""Summarize paired Omniglot curves and stratified bootstrap intervals."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import statistics


def load_runs(root):
    runs = defaultdict(dict)
    signature = None
    for resource_file in sorted(Path(root).glob("*/resources.json")):
        directory = resource_file.parent
        config = json.loads((directory / "config.json").read_text())
        resources = json.loads(resource_file.read_text())
        rows = [json.loads(line) for line in (directory / "episodes.jsonl").read_text().splitlines()]
        if len(rows) != config["episodes"]:
            raise ValueError(f"Incomplete episode set in {directory}")
        pairing = [(row["episode_id"], row["graph_id"], row["alphabet"], row["classes"], row["indices"]) for row in rows]
        if signature is None:
            signature = pairing
        elif signature != pairing:
            raise ValueError(f"Unpaired episodes in {directory}")
        if config["seed"] in runs[config["variant"]]:
            raise ValueError(f"Duplicate run in {directory}")
        runs[config["variant"]][config["seed"]] = (rows, resources)
    return runs


def interval(differences, alphabet, *, draws=4000):
    """Resample training seeds and alphabets, then episodes within each alphabet."""
    groups = defaultdict(list)
    for index, name in enumerate(alphabet):
        groups[name].append(index)
    blocks = list(groups.values())
    rng = random.Random(613)
    estimates = []
    for _ in range(draws):
        seed_rows = rng.choices(differences, k=len(differences))
        episode_ids = [i for block in rng.choices(blocks, k=len(blocks))
                       for i in rng.choices(block, k=len(block))]
        estimates.append(statistics.mean(row[i] for row in seed_rows for i in episode_ids))
    estimates.sort()
    return [estimates[int(0.025 * draws)], estimates[int(0.975 * draws)]]


def summarize(root):
    runs = load_runs(root)
    seeds = sorted(runs["coherent"])
    if not seeds or any(sorted(by_seed) != seeds for by_seed in runs.values()):
        raise ValueError("All methods must have identical evaluation seeds")
    rows = {}
    for method, by_seed in sorted(runs.items()):
        episodes = [row for seed in seeds for row in by_seed[seed][0]]
        means = [statistics.mean(row["classification_error_auc"] for row in by_seed[seed][0]) for seed in seeds]
        differences = [[a["classification_error_auc"] - b["classification_error_auc"]
                        for a, b in zip(runs["coherent"][seed][0], by_seed[seed][0], strict=True)]
                       for seed in seeds]
        alphabets = [row["alphabet"] for row in by_seed[seeds[0]][0]]
        resources = [by_seed[seed][1] for seed in seeds]
        rows[method] = {
            "mean_auc": statistics.mean(means),
            "auc_by_seed": dict(zip(seeds, means)),
            "relative_auc_reduction_coherent": (statistics.mean(means) - statistics.mean(
                row["classification_error_auc"] for seed in seeds for row in runs["coherent"][seed][0]
            )) / statistics.mean(means),
            "paired_coherent_minus_method_ci95": interval(differences, alphabets) if method != "coherent" else [0, 0],
            "accuracy_at_steps": {
                step: 1 - statistics.mean(row["steps_error_ce"][i][1] for row in episodes)
                for i, (step, _, _) in enumerate(episodes[0]["steps_error_ce"])
            },
            "cross_entropy_at_20": statistics.mean(row["steps_error_ce"][-1][2] for row in episodes),
            "resources": {
                "prior_total": resources[0]["prior_total"],
                "adaptation": resources[0]["adaptation"],
                "affine_macs_per_example": resources[0].get("affine_macs_per_example"),
                "sum_training_forward_affine_macs": sum(r["training_forward_affine_macs"] for r in resources),
                "median_train_seconds": statistics.median(r["training_seconds"] for r in resources),
                "max_peak_rss_kib": max(r["peak_rss_kib"] for r in resources),
            },
        }
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs")
    print(json.dumps(summarize(parser.parse_args().runs), indent=2))

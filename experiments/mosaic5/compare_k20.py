"""Paired descriptive comparisons for Mosaic V at 20 labelled examples/class.

Run from the repository root with python -m experiments.mosaic5.compare_k20.
The CSV holds counts of correct top-1 predictions, not percentages. Columns
spatial_static and spatial_growth correspond to static and frequency in the
original t020m{bank} plans. Each row shares the same support and query IDs.
"""
import csv
from itertools import product
import json
from pathlib import Path

from .stats import describe


DATA = Path(__file__).resolve().parents[2] / "docs" / "mosaic5"
METHODS = ("cnn", "cnn_aug", "spatial_static", "spatial_growth")


def load_scores():
    scores = {"c100": {}, "c10": {}}
    with (DATA / "k20-cnn.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            task = row["task"]
            domain = "c10" if task == "c10all" else "c100"
            key = task, int(row["bank"]), int(row["support"])
            n = int(row["n"])
            counts = {name: int(row[name]) for name in METHODS}
            if key in scores[domain] or n != (10000 if domain == "c10" else 500):
                raise ValueError(f"Duplicate cell or invalid query count: {key}")
            if not all(0 <= c <= n for c in counts.values()):
                raise ValueError(f"Invalid correct count: {key}")
            scores[domain][key] = counts
    return scores


def main():
    reference = json.loads((DATA / "stats_extra.json").read_text(encoding="utf-8"))["K20"]
    for domain, cells in load_scores().items():
        tasks = ["c10all"] if domain == "c10" else [f"c{i}" for i in range(12, 20)]
        if set(cells) != set(product(tasks, range(5), range(3))):
            raise ValueError(f"Unexpected cells: {domain}")
        ref = reference[domain]["methods"]
        n = 10000 if domain == "c10" else 500
        print(domain, len(cells), "paired cells")
        for method in METHODS:
            correct = sum(row[method] for row in cells.values())
            accuracy = 100 * correct / (len(cells) * n)
            if correct != ref[method]["correct"] or abs(accuracy - ref[method]["mean"]) > 1e-9:
                raise ValueError(f"Mismatch with published counts: {domain} {method}")
            print(f"  {method:16s} {accuracy:.4f}%")
        for method in ("spatial_static", "spatial_growth"):
            for control in ("cnn", "cnn_aug"):
                delta = {k: 100 * (v[method] - v[control]) / n for k, v in cells.items()}
                result = describe(delta, family=8)  # 2 domains x 2 Mosaic variants x 2 controls
                lo, hi = result["ci95"]
                adj_lo, adj_hi = result["ci_adjusted"]
                print(f"  {method} - {control}: {result['mean']:+.4f} pp "
                      f"(95% CI {lo:+.4f}, {hi:+.4f}; "
                      f"Bonferroni {adj_lo:+.4f}, {adj_hi:+.4f})")


if __name__ == "__main__":
    main()

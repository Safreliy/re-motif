"""Exploratory English-only map-by-corpus interaction in the two domains.

The same pair of trained maps must be applied to both corpora. This contrast
cancels a domain-independent preference for either map on the additive scale.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from .bank import read
from .paired import bootstrap, unique, rows, replay
from .real_a import dev


def interaction(pg, fiqa, groups, draws=10000):
    """Inputs are PG-map minus FiQA-map, averaged over seeds by query."""
    rng = np.random.default_rng(808)
    p = bootstrap(pg, groups, draws, rng)
    f = bootstrap(fiqa, np.arange(len(fiqa)), draws, rng)
    return {
        name: {"pg_en_own": pg[:, i].mean(), "fiqa_own": -fiqa[:, i].mean(),
               "interaction": pg[:, i].mean() - fiqa[:, i].mean(),
               "ci95": np.quantile(p[:, i] - f[:, i], [.025, .975]).tolist()}
        for i, name in enumerate(("ndcg10", "recall50"))
    }


def compare_maps(datasets, scores):
    deltas = {}
    for domain, labels in datasets.items():
        own_pg, own_fiqa = (np.asarray(scores[domain][k]) for k in ("pg", "fiqa"))
        if own_pg.shape != own_fiqa.shape or own_pg.ndim != 3:
            raise ValueError("same number of seed runs required for both maps")
        delta = own_pg.mean(axis=0) - own_fiqa.mean(axis=0)
        if len(delta) != len(labels):
            raise ValueError("inconsistent cohort")
        if domain == "pg":
            en = [i for i, k in enumerate(sorted(labels)) if labels[k]["lang"] == "en"]
            groups = [labels[sorted(labels)[i]]["family"] for i in en]
            delta = delta[en]
        deltas[domain] = delta
    return interaction(deltas["pg"], deltas["fiqa"], groups)


def dev_comparison(directory, datasets):
    record = read(directory / "swap.json")
    result = {}
    for method in ("address", "private", "lora"):
        scores = {d: {"pg": [], "fiqa": []} for d in datasets}
        for name, run in record["runs"].items():
            if run["method"] != method or name.startswith("07."):
                continue
            for domain, labels in datasets.items():
                path = directory / run["results"][domain]["ranks"]
                scores[domain][run["map_domain"]].append(replay(labels, unique(rows(path))))
        result[method] = compare_maps(datasets, scores)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("pg_dev", type=Path)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    labels = {"pg": unique(rows(args.pg_dev)), "fiqa": dev(args.archive)}
    print(json.dumps(dev_comparison(args.directory, labels), indent=2))

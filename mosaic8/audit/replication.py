"""Check the multiseed D8 dev study including all per-example ranks and timing medians."""
import argparse
import json
from pathlib import Path
from statistics import median
import numpy as np

from .bank import read
from .paired import replay, rows, unique, slices
from .real_a import dev
from .speed import run


def replication(pg, archive, folder, reported):
    folders = [folder / f"s{s}.L48" for s in (17, 18, 19)]
    d = run(folders, pg, archive)
    datasets = {"pg": unique(rows(pg)), "fiqa": dev(archive)}
    out = {}
    for row in read(reported):
        name = row["candidate"]
        records = [r for r in d["results"] if r["variant"] == name]
        reference = [r for r in d["results"] if r["variant"] == row["reference"]]
        if len(records) != 3 or len(reference) != 3:
            raise ValueError("incomplete replication")
        out[name] = {}
        for label, parts in (("reference", reference), ("candidate", records)):
            target = row["medians"][label]
            for field, mode, stat in (("qps", "large", "queries_per_s"), ("p50_ms", "single", "p50_ms"),
                                      ("p95_ms", "single", "p95_ms")):
                value = median(p[mode][stat] for p in parts)
                np.testing.assert_allclose(value, target[field])
            out[name][label] = {field: target[field] for field in ("qps", "p50_ms", "p95_ms", "state_bytes")}
        for domain, labels in datasets.items():
            scores = []
            for method in (row["reference"], name):
                scores.append([replay(labels, unique(rows(p / f"{method}.{domain}.dev.ranks.jsonl")))
                               for p in folders])
            result = slices(domain, labels, *scores)["all"]
            for m in ("ndcg10", "recall50"):
                a = row["quality"][domain + ".dev"][m]
                np.testing.assert_allclose(a["delta"], result[m]["delta"], atol=1e-10)
                np.testing.assert_allclose(a["ci95"], result[m]["ci95"], atol=1e-10)
            out[name][domain] = result
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("pg", "archive", "folder", "reported"):
        parser.add_argument(field, type=Path)
    print(json.dumps(replication(**vars(parser.parse_args())), indent=2))

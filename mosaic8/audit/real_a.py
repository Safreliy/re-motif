"""Audit real-index A ranks using official FiQA dev and only open PG diagnostics."""
import argparse
import csv
import io
import json
import zipfile
from pathlib import Path

import numpy as np

from .paired import digest, rows, unique, replay


def dev(archive):
    if digest(archive) != "32c7df99ed21252fdfb2cf3f5673502a8d245ee0c44c4a133570d92ce2b3ad02":
        raise ValueError("FiQA hash mismatch")
    pos = {}
    with zipfile.ZipFile(archive) as z, z.open("fiqa/qrels/dev.tsv") as stream:
        for row in csv.DictReader(io.TextIOWrapper(stream), delimiter="\t"):
            if float(row["score"]) > 0:
                pos.setdefault(row["query-id"], []).append(row["corpus-id"])
    return {q: {"pos": ds} for q, ds in pos.items()}


def audit(directory, domain, labels):
    results = []
    for dtype in ("float16", "float32"):
        prefix = f"{domain}_torch.{dtype}"
        path = directory / (prefix + ".json")
        stats = json.loads(path.read_text(encoding="utf-8"))
        base = unique(rows(directory / (prefix + "_base.jsonl")))
        if domain == "pg" and labels.keys() != base.keys():
            raise ValueError("PG diagnostic IDs differ")
        subset = {qid: labels[qid] for qid in base}
        for variant in ("base", "32contiguous", "64contiguous", "128contiguous", "64activity_norm"):
            path = directory / f"{prefix}_{variant}.jsonl"
            data = unique(rows(path))
            values = replay(subset, data)
            metrics = stats[variant] if variant == "base" else stats[variant]["metrics"]
            mean = values.mean(axis=0)
            np.testing.assert_allclose([metrics["ndcg10"], metrics["recall50"]], mean, atol=1e-7)
            order = np.asarray([data[q]["ranked"] for q in base])
            original = np.asarray([base[q]["ranked"] for q in base])
            flips = [{"qid": q, "from": base[q]["ranked"][0], "to": data[q]["ranked"][0],
                      "gap": base[q]["scores"][0] - base[q]["scores"][1]}
                     for q in base if data[q]["ranked"][0] != base[q]["ranked"][0]]
            results.append(dict(flips=flips, domain=domain, dtype=dtype, variant=variant, n=len(data),
                                top1=int((order[:, 0] != original[:, 0]).sum()),
                                changed=int((order != original).sum()), positions=int(order.size),
                                ndcg10=float(mean[0]), recall50=float(mean[1]), sha256=digest(path)))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("diagnostic", type=Path)
    args = parser.parse_args()
    pg = {r["id"]: {"pos": [r["expected_page"].split("/")[-1]]} for r in rows(args.diagnostic)}
    print(json.dumps(audit(args.directory, "pg", pg) +
                     audit(args.directory, "fiqa", dev(args.archive)), indent=2))

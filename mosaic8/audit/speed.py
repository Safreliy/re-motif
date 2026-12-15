"""Recompute D timing, NVML energy, and dev quality directly from captured files."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from .paired import digest, replay, rows, unique
from .real_a import dev


def expect(actual, recorded, what):
    if not math.isclose(actual, recorded, rel_tol=1e-7, abs_tol=1e-10):
        raise ValueError(f"{what}: {actual} vs recorded {recorded}")


def timing(record):
    values = sorted(record["latency_ms"])
    if len(values) != record["repeats"] or not all(math.isfinite(v) and v > 0 for v in values):
        raise ValueError("bad sample size or duration")
    for p in (50, 95):
        expect(values[math.ceil(len(values) * p / 100) - 1], record[f"p{p}_ms"], f"p{p}")
    count = record["batch"] * record.get("throughput_steps", record["repeats"])
    expect(count / record["throughput_s"], record["queries_per_s"], "batch throughput")
    if record.get("board_end_mJ") is not None and record.get("board_start_mJ") is not None:
        joules_per_k = (record["board_end_mJ"] - record["board_start_mJ"]) / count
        if joules_per_k > 0 or record["board_J_1k"] is not None:
            expect(joules_per_k, record["board_J_1k"], "NVML cumulative energy / 1000")
    if record["peak_alloc_bytes"] > record["peak_reserved_bytes"]:
        raise ValueError("peak allocation exceeds reserved memory")
    return {k: record.get(k) for k in (
        "batch", "length", "repeats", "p50_ms", "p95_ms", "queries_per_s",
        "throughput_s", "peak_alloc_bytes", "state_bytes", "ffn_linear_bytes",
        "board_J_1k", "energy_source")}


def run(directories, pg, archive, lexical=None):
    labels = {"pg": unique(rows(pg)), "fiqa": dev(archive)}
    indexes, token_sets, results = {}, {}, []

    def quality(domain, path, reference):
        if reference:
            if domain == "pg" and digest(pg) != reference["queries_sha256"]:
                raise ValueError(f"{path}: different PG questions")
            if digest(path) != reference["ranks_sha256"]:
                raise ValueError(f"{path}: different rank checksum")
            identity = tuple(reference[k] for k in
                             ("queries_sha256", "docs_sha256", "index_sha256", "index_bytes"))
            if indexes.setdefault(domain, identity) != identity:
                raise ValueError(f"{path}: different corpus, index or queries")
        data = replay(labels[domain], unique(rows(path)))
        ndcg, recall = data.mean(0)
        if reference:
            expect(reference["ndcg10"], ndcg, str(path))
            expect(reference["recall50"], recall, str(path))
        out = dict(n=len(data), ndcg10=ndcg, recall50=recall, sha256=digest(path))
        if domain == "pg":
            for lang in ("ru", "en"):
                mask = [labels[domain][q]["lang"] == lang for q in sorted(labels[domain])]
                out[lang] = data[mask].mean(0).tolist()
        return out

    if lexical:
        results.append(dict(variant="BM25", **{
            domain: quality(domain, lexical / f"bm25_{domain}_dev.jsonl", None)
            for domain in labels}))
    for directory in directories:
        config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        seed = config["args"]["seed"]
        for path in sorted(directory.glob("*.json")):
            if path.name.endswith((".error.json", ".mask.json")):
                continue
            record = json.loads(path.read_text(encoding="utf-8"))
            if "single" not in record:
                continue
            out = dict(run=directory.name, variant=record["variant"], graph=record.get("graph", False),
                       sha256=digest(path))
            for mode in ("single", "large"):
                row = record[mode]
                key = f'{seed}-{mode}-{row["length"]}-{row["batch"]}'
                if token_sets.setdefault(key, row["tokens_sha256"]) != row["tokens_sha256"]:
                    raise ValueError(f"{path}: token batches differ")
                out[mode] = timing(row)
            for domain in labels:
                if f"{domain}.dev" in record.get("fixed", {}):
                    ranks = directory / f"{path.stem}.{domain}.dev.ranks.jsonl"
                    out[domain] = quality(domain, ranks, record["fixed"][f"{domain}.dev"])
            results.append(out)
    return dict(indexes=indexes, token_sets=token_sets, results=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pg_dev", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("directories", type=Path, nargs="+")
    parser.add_argument("--lexical", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.directories, args.pg_dev, args.archive, args.lexical), indent=2))

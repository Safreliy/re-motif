"""Recompute dev runs from CE archives without loading remote model code or weights."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from .bank import read
from .paired import digest, unique, rows, replay, slices
from .real_a import dev


def manifest_check(path):
    entries = read(path)
    verified = 0
    for name, info in entries.items():
        if not info["included"]:
            continue
        file = (path.parent / name).resolve()
        if not file.is_relative_to(path.parent.resolve()):
            raise ValueError("path outside result directory")
        if file.stat().st_size != info["bytes"] or digest(file) != info["sha256"]:
            raise ValueError(f"modified file {file}")
        verified += 1
    return dict(verified=verified, omitted=len(entries) - verified, sha256=digest(path))


def check(queries, path, recorded):
    value = replay(queries, unique(rows(path)))
    if len(value) != recorded["n"]:
        raise ValueError(f"{path}: incorrect query count")
    np.testing.assert_allclose(value.mean(0), [recorded["ndcg10"], recorded["recall50"]], atol=1e-7)
    return value


def swaps(path, domains):
    out, matrices = {}, {}
    for name, run in read(path)["runs"].items():
        out[name] = {}
        for domain, info in run["results"].items():
            ranks = path.parent / info["ranks"]
            if digest(ranks) != info["ranks_sha256"]:
                raise ValueError(f"{ranks}: different rank SHA")
            matrix = check(domains[domain], ranks, info)
            key = (domain, run["method"], run["seed"], run["map_domain"])
            if key in matrices and matrices[key] != info["ranks_sha256"]:
                raise ValueError(f"return to {key} was not identical")
            matrices[key] = info["ranks_sha256"]
            out[name][domain] = {"mean": matrix.mean(0).tolist(), "sha256": matrices[key]}
            if domain == "pg":
                for lang in ("ru", "en"):
                    mask = [domains[domain][q]["lang"] == lang for q in sorted(domains[domain])]
                    out[name][domain][lang] = matrix[mask].mean(0).tolist()
    return out


def series(path, labels, baseline, manifest=None):
    summary = read(path)
    entries = read(manifest) if manifest else {}
    manifest_only = []
    domain = summary["args"]["domain"]
    groups = defaultdict(list)
    sizes, durations = defaultdict(list), defaultdict(list)
    for name, run in sorted(summary["runs"].items()):
        method = run["method"]
        candidate = path.parent / f"{name}.pt"
        if not candidate.exists() and manifest:
            key = candidate.relative_to(manifest.parent).as_posix()
            info = entries[key]
            if (info["included"] or info["sha256"] != run["map_sha256"]
                    or info["bytes"] != run["map_bytes"]):
                raise ValueError(f"{candidate}: inconsistent manifest")
            manifest_only.append(key)
        elif digest(candidate) != run["map_sha256"] or candidate.stat().st_size != run["map_bytes"]:
            raise ValueError(f"{candidate}: different map")
        groups[method].append(check(labels, path.parent / f"{name}.dev.jsonl", run["dev"]))
        sizes[method].append(run["map_bytes"])
        durations[method].append(run["train_seconds"])
    records = {}
    for method, values in groups.items():
        result = slices(domain, labels, [baseline], values)["all"]
        result["map_bytes"] = sizes[method]
        result["train_seconds"] = durations[method]
        records[method] = result
    return dict(config=summary["args"], results=records, **({"manifest_only": manifest_only} if manifest else {}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("pg", type=Path)
    parser.add_argument("fiqa", type=Path)
    args = parser.parse_args()
    datasets = {"pg": unique(rows(args.pg)), "fiqa": dev(args.fiqa)}
    root = args.root / "ce"
    result = dict(manifest=manifest_check(args.root / "ce3.manifest.json"),
                  swap=swaps(root / "swap2" / "swap.json", datasets))
    for domain, labels in datasets.items():
        base = replay(labels, unique(rows(root / "swap2" / f"{domain}.dev.00.base.0.fixed.base.jsonl")))
        for suffix in ("3", "BC"):
            name = domain + suffix
            result[name] = series(root / name / "summary.json", labels, base)
    print(json.dumps(result, indent=2))

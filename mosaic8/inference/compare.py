"""Paired D summaries from preserved JSON, rank hashes and synchronized windows."""
import argparse
import gzip
import hashlib
import json
import statistics
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def ranks(root, name, split, expected):
    path = root / f"{name}.{split}.ranks.jsonl"
    raw = path.read_bytes() if path.exists() else gzip.decompress(Path(str(path)+".gz").read_bytes())
    if hashlib.sha256(raw).hexdigest() != expected["ranks_sha256"]:
        raise ValueError(f"Rank file hash mismatch: {path}")
    rows = [json.loads(line) for line in raw.splitlines() if line]
    result = {row["id"]: row for row in rows}
    if len(result) != len(rows) or len(rows) != expected["n"]:
        raise ValueError(f"Invalid qids: {path}")
    for row in rows:
        if len(set(row["ranked"][:50])) != 50:
            raise ValueError(f"Need 50 unique ranked pages in {path}")
    for metric in ("ndcg10", "recall50"):
        if abs(statistics.mean(row[metric] for row in rows) - expected[metric]) > 1e-7:
            raise ValueError(f"Rank and aggregate disagree: {path}")
    return result


def summarize(arrays, qids, family):
    """arrays shape: seeds x [reference, candidate] x qids."""
    x = np.asarray(arrays)
    delta = x[:, 1] - x[:, 0]
    means = delta.mean(axis=0)
    _, inv = np.unique(family, return_inverse=True)
    sums = np.bincount(inv, weights=means)
    counts = np.bincount(inv)
    rng = np.random.default_rng(808)
    sampled = []
    for _ in range(100):
        ix = rng.integers(len(sums), size=(100, len(sums)))
        sampled.extend(sums[ix].sum(axis=1) / counts[ix].sum(axis=1))
    order = np.argsort(means)
    def examples(idx, sign):
        return [(qids[j], float(means[j])) for j in idx[:3] if sign*means[j] > 0]
    return dict(queries=len(qids), clusters=len(sums), reference=float(x[:, 0].mean()),
                candidate=float(x[:, 1].mean()), seed_means=x.mean(axis=-1).tolist(),
                delta=float(means.mean()), ci95=np.quantile(sampled, [.025, .975]).tolist(),
                wins=int((means > 0).sum()), losses=int((means < 0).sum()),
                improved=examples(order[::-1], 1), regressed=examples(order, -1))


def compare(roots, ref, candidate):
    roots = [Path(p) for p in roots]
    pairs = []
    metrics = {}
    for root in roots:
        cfg = read(root/"config.json")["args"]
        original = read(root/f"{ref}.json")
        variant = read(root/f"{candidate}.json")
        for split, info in original.get("fixed", {}).items():
            other = variant["fixed"][split]
            for k in ("index_sha256", "queries_sha256", "docs_sha256"):
                if info[k] != other[k]:
                    raise ValueError(f"Unpaired {k}: {root}")
            metrics.setdefault(split, []).append((ranks(root, ref, split, info),
                                                   ranks(root, candidate, split, other)))
        for i in range(cfg.get("rounds", 1)):
            suffix = ".json" if i == 0 else f".r{i}.json"
            a, b = (read(root/(name+suffix)) for name in (ref, candidate))
            for mode in ("single", "large"):
                for k in ("tokens_sha256", "batch", "length", "warmup", "repeats"):
                    if a[mode][k] != b[mode][k]:
                        raise ValueError(f"Different {mode} {k}: {root}")
            def details(x):
                s, l = x["single"], x["large"]
                return dict(p50_ms=s["p50_ms"], p95_ms=s["p95_ms"], qps=l["queries_per_s"],
                            joules_1k=l["board_J_1k"] if l["throughput_s"] >= 10 else None,
                            live=l["live_bytes"], peak=l["peak_alloc_bytes"],
                            state_bytes=s["state_bytes"])
            pairs.append(dict(root=str(root), seed=cfg["seed"], round=i, reference=details(a),
                              candidate=details(b)))
    quality = paired_metrics(metrics, len(roots))
    def med(key, field):
        vs = [row[key][field] for row in pairs]
        return statistics.median(vs) if None not in vs else None
    medians = {key: {k: med(key, k) for k in pairs[0][key]} for key in ("reference", "candidate")}
    return dict(reference=ref, candidate=candidate, timings=pairs, medians=medians, quality=quality)


def paired_metrics(metrics, seed_count):
    quality = {}
    for split, inputs in metrics.items():
        if len(inputs) != seed_count:
            raise ValueError(f"Missing rank files for {split}")
        qids = sorted(inputs[0][0])
        family = [inputs[0][0][q]["family"] if split.startswith("pg.") else q for q in qids]
        if any(sorted(rows) != qids for pair in inputs for rows in pair):
            raise ValueError("Different qids")
        quality[split] = {}
        for k in ("ndcg10", "recall50"):
            arrays = [[[rows[q][k] for q in qids] for rows in pair] for pair in inputs]
            quality[split][k] = summarize(arrays, qids, family)
    return quality


def compare_replay(root, plan_path):
    """Verify inclusion, seeds and file hashes against the exact replay plan."""
    plan, report = read(plan_path), read(root/"summary.json")
    if hashlib.sha256(plan_path.read_bytes()).hexdigest() != report["plan_sha256"]:
        raise ValueError("Selection manifest changed")
    variants = {v["id"]: v for v in plan["variants"]}
    records = {r["tag"] for v in variants.values() for r in v["records"]}
    if records != set(report["runs"]):
        raise ValueError("Incomplete or extra replay runs")
    data, digests = {}, {}
    for name, v in variants.items():
        data[name] = {}
        for r in v["records"]:
            row = report["runs"][r["tag"]]
            for k, value in r.items():
                if k != "expected_dev" and row[k] != value:
                    raise ValueError(f"Mismatched {k} for {name}")
            if row["id"] != name:
                raise ValueError(f"Different run ID for {name}")
            current = data[name][r["seed"]] = {}
            for domain in v["domains"]:
                key = domain+"."+report["split"]
                meta = row["fixed"][key]
                hashes = [meta[k+"_sha256"] for k in ("docs", "index", "queries")]
                if digests.setdefault(key, hashes) != hashes:
                    raise ValueError(f"Different inputs in {key}")
                for k in ("docs_sha256", "index_sha256"):
                    if meta[k] != r["expected_dev"][domain][k]:
                        raise ValueError(f"Reference {k} changed")
                current[key] = ranks(root, r["tag"], key, meta)
    return all_contrasts(variants, data)


def all_contrasts(variants, data):
    comparisons = []
    contrasts = [(v["id"], v, ref) for v in variants.values()
                 for ref in [v["comparison"], *v.get("additional_comparisons", [])]]
    for name, v, reference in contrasts:
        if reference in (None, "paired FP16 baseline"):
            continue
        baseline = data[reference]
        pairs = {}
        for seed, result in data[name].items():
            ref = next(iter(baseline.values())) if len(baseline) == 1 else baseline[seed]
            for key, rows in result.items():
                pairs.setdefault(key, []).append((ref[key], rows))
        comparisons.append(dict(reference=reference, candidate=name, role=v["role"],
                                seeds=v["seeds"], quality=paired_metrics(pairs, len(v["seeds"]))))
    return comparisons


def compare_original(root, plan_path):
    variants = {v["id"]: v for v in read(plan_path)["variants"]}
    data, digests = {}, {}
    for name, v in variants.items():
        data[name] = {}
        for r in v["records"]:
            path = root/r["source"]
            row = read(path)
            current = data[name][r["seed"]] = {}
            for d, meta in r["expected_dev"].items():
                split = d+".dev"
                hashes = [meta[k+"_sha256"] for k in ("docs", "index", "queries")]
                if digests.setdefault(split, hashes) != hashes or row["fixed"][split] != meta:
                    raise ValueError("Development files changed")
                current[split] = ranks(path.parent, path.stem, split, meta)
    return all_contrasts(variants, data)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("roots", nargs="+", type=Path)
    p.add_argument("--ref", default="fp16")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--candidates", nargs="+")
    mode.add_argument("--plan", type=Path, help="audit one replay directory against this selection")
    p.add_argument("--original-dev", action="store_true", help="read development sources in the plan")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.plan:
        if len(args.roots) != 1:
            p.error("Supply exactly one replay root")
        data = (compare_original if args.original_dev else compare_replay)(args.roots[0], args.plan)
    else:
        data = [compare(args.roots, args.ref, c) for c in args.candidates]
    args.out.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf8")


if __name__ == "__main__":
    main()

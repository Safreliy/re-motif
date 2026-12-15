"""Independent replay from ordered document IDs and binary judgments.

python -m mosaic8.audit.paired pg test.jsonl base.jsonl --candidate a.jsonl b.jsonl
Each path corresponds to one seed. Supply an already locked evaluation split.
"""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def digest(path):
    sha = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            sha.update(block)
    return sha.hexdigest()


def rows(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8-sig") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def unique(records):
    data = {}
    for row in records:
        qid = str(row["id"])
        if qid in data:
            raise ValueError(f"duplicate query {qid}")
        data[qid] = row
    return data


def metrics(ordered, relevant):
    positives = set(relevant)
    if not positives or len(positives) != len(relevant):
        raise ValueError("missing or duplicated positive")
    if len(ordered) < 50 or len(set(ordered)) != len(ordered):
        raise ValueError("need at least 50 unique pages")
    discounts = [1 / math.log2(k + 2) for k in range(10)]
    gain = sum(w for d, w in zip(ordered, discounts) if d in positives)
    ideal = sum(discounts[:len(positives)])
    return gain / ideal, len(positives.intersection(ordered[:50])) / len(positives)


def replay(queries, ranks, pages=None):
    if queries.keys() != ranks.keys():
        missing = sorted(queries.keys() - ranks.keys())
        extra = sorted(ranks.keys() - queries.keys())
        raise ValueError(f"unpaired queries: missing {missing[:3]}, extra {extra[:3]}")
    values = []
    for qid in sorted(queries):
        pos = queries[qid]["pos"]
        row = ranks[qid]
        docs = row["ranked"] if "ranked" in row else row["top"]
        if "scores" in row:
            scores = row["scores"]
            if (len(scores) != len(docs) or not all(map(math.isfinite, scores))
                    or any(a < b for a, b in zip(scores, scores[1:]))):
                raise ValueError(f"{qid}: malformed or unsorted scores")
        for tag in ("family", "lang"):
            if tag in row and tag in queries[qid] and row[tag] != queries[qid][tag]:
                raise ValueError(f"{qid}: mismatched {tag}")
        if pages is not None and not pages.issuperset(set(docs).union(pos)):
            raise ValueError(f"{qid}: unknown document")
        try:
            value = metrics(docs, pos)
            for name, score in zip(("ndcg10", "recall50"), value):
                if name in row and not math.isclose(row[name], score, abs_tol=1e-6):
                    raise ValueError(f"recorded {name} {row[name]} != {score}")
            values.append(value)
        except ValueError as error:
            raise ValueError(f"{qid}: {error}") from error
    return np.array(values)


def bootstrap(delta, groups, draws=10_000, seed=808):
    """Query-weighted means after resampling clusters with replacement."""
    if len(groups) != len(delta) or not len(groups):
        raise ValueError("expected one cluster per query")
    _, keys, sizes = np.unique(groups, return_inverse=True, return_counts=True)
    totals = np.zeros((len(sizes), delta.shape[1]))
    np.add.at(totals, keys, delta)
    rng = np.random.default_rng(seed)
    estimates = []
    for start in range(0, draws, 256):
        indices = rng.integers(len(sizes), size=(min(256, draws - start), len(sizes)))
        estimates.append(totals[indices].sum(1) / sizes[indices].sum(1)[:, None])
    return np.vstack(estimates)


def interval(delta, groups, draws=10_000, seed=808):
    return np.quantile(bootstrap(delta, groups, draws, seed), [0.025, 0.975], axis=0).T


def compare(control, candidate, groups):
    # Shape is seed × query × metric. Training variance is reported separately.
    x, y = np.asarray(control), np.asarray(candidate)
    if x.ndim != 3 or y.ndim != 3 or x.shape[1:] != y.shape[1:]:
        raise ValueError("incompatible paired scores")
    delta = y.mean(0) - x.mean(0)
    ci = interval(delta, groups)
    result = {"queries": len(groups), "clusters": len(set(groups))}
    for j, name in enumerate(("ndcg10", "recall50")):
        result[name] = {
            "control": float(x[:, :, j].mean()),
            "candidate": float(y[:, :, j].mean()),
            "control_seeds": x[:, :, j].mean(1).tolist(),
            "candidate_seeds": y[:, :, j].mean(1).tolist(),
            "delta": float(delta[:, j].mean()),
            "ci95": ci[j].tolist(),
            "wins": int((delta[:, j] > 1e-12).sum()),
            "losses": int((delta[:, j] < -1e-12).sum()),
        }
    return result


def slices(domain, queries, control, candidate):
    ids = sorted(queries)
    groups = [queries[q]["family"] if domain == "pg" else q for q in ids]
    out = {"all": compare(control, candidate, groups)}
    if domain == "pg":
        langs = np.array([queries[q]["lang"] for q in ids])
        for lang in sorted(set(langs)):
            mask = langs == lang
            out[str(lang)] = compare(np.asarray(control)[:, mask],
                                     np.asarray(candidate)[:, mask], np.array(groups)[mask])
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domain", choices=["pg", "fiqa"])
    parser.add_argument("queries", type=Path)
    parser.add_argument("baseline", nargs="+", type=Path)
    parser.add_argument("--candidate", required=True, nargs="+", type=Path)
    parser.add_argument("--docs", type=Path)
    args = parser.parse_args()
    labels = unique(rows(args.queries))
    pages = {str(d["page"]) for d in rows(args.docs)} if args.docs else None

    def read_group(paths):
        if len(set(map(Path.resolve, paths))) != len(paths):
            raise ValueError("duplicate seed file")
        return [replay(labels, unique(rows(p)), pages) for p in paths]

    result = slices(args.domain, labels, read_group(args.baseline), read_group(args.candidate))
    result["sha256"] = {str(p): digest(p) for p in
                        [args.queries, args.docs, *args.baseline, *args.candidate] if p}
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

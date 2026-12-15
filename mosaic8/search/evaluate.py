"""Exact cosine retrieval with binary judgments, grouped by maximum page score."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from mosaic8.data.prepare import rows, write


def read(x):
    return list(rows(Path(x))) if isinstance(x, (Path, str)) else list(x)


def vectors(x, n):
    if isinstance(x, (Path, str)):
        x = np.load(x)
    if hasattr(x, "detach"):
        x = x.detach().float().cpu().numpy()
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2 or len(x) != n or not np.isfinite(x).all():
        raise ValueError(f"bad embeddings: {x.shape}, expected {n} rows")
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    if (norm == 0).any():
        raise ValueError("zero embedding")
    return x / norm


def metrics(ranked, pos):
    pos = set(pos)
    if not pos:
        raise ValueError("empty judgments")
    dcg = sum(1 / math.log2(i+2) for i,d in enumerate(ranked[:10]) if d in pos)
    ideal = sum(1 / math.log2(i+2) for i in range(min(10, len(pos))))
    return dict(ndcg10=dcg/ideal, recall50=len(pos.intersection(ranked[:50]))/len(pos))


def rank(docs, queries, score_rows, out=None):
    pages = list(dict.fromkeys(d["page"] for d in docs))
    idx = {p:i for i,p in enumerate(pages)}
    reduce = len(pages) != len(docs)
    if reduce:
        inv = np.array([idx[d["page"]] for d in docs])
    results = []
    for q,s in zip(queries, score_rows, strict=True):
        if reduce:
            pool = np.full(len(pages), -np.inf, dtype=s.dtype)
            np.maximum.at(pool, inv, s)
            s = pool
        if len(s) != len(pages) or not np.isfinite(s).all():
            raise ValueError("invalid score array")
        k = min(50,len(s))
        threshold = np.partition(s, -k)[-k]
        ids = np.flatnonzero(s >= threshold)
        top = ids[np.argsort(-s[ids], kind="stable")[:k]]
        ranked = [pages[j] for j in top]
        r = dict(id=q["id"], family=q.get("family", q["id"]), lang=q.get("lang"),
                 ranked=ranked, scores=s[top].tolist())
        if "pos" in q:
            if not all(p in idx for p in q["pos"]):
                raise ValueError(f"unknown relevant page for {q['id']}")
            r.update(metrics(ranked,q["pos"]))
            if q.get("neg"):
                r["contrast"] = int(max(s[idx[p]] for p in q["pos"]) > s[idx[q["neg"][0]]])
        results.append(r)
    if out is not None:
        write(Path(out),results)
    summary = {"n":len(results)}
    for name in ("ndcg10","recall50","contrast"):
        values = [r[name] for r in results if name in r]
        if values:
            if len(values) != len(results):
                raise ValueError("partially labeled queries")
            summary[name] = sum(values)/len(values)
    return summary


def evaluate(docs, queries, D, Q, out=None):
    docs, queries = read(docs), read(queries)
    D, Q = vectors(D,len(docs)), vectors(Q,len(queries))
    return rank(docs, queries, (s for i in range(0,len(Q),128)
                               for s in Q[i:i+128] @ D.T), out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ["docs","queries","D","Q","out"]:
        p.add_argument(key)
    print(json.dumps(evaluate(**vars(p.parse_args()))))

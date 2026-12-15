"""Full page ranks on the 20 diagnostic pairs only. Never used for selection."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import re

import numpy as np

from .paired import digest, rows

SCORES = Path(__file__).with_name("results") / "diag_scores.npy.gz"


def lexical(docs, questions):
    # Collect counts only for terms in diagnostic queries.
    def terms(x):
        return Counter(re.findall(r"\w+", x["text"].casefold()))
    qs = [terms(q) for q in questions]
    vocab = {w: i for i, w in enumerate(sorted(set().union(*qs)))}
    counts = np.zeros((len(vocab), len(docs)))
    length = np.zeros(len(docs))
    for j, doc in enumerate(docs):
        freq = terms(doc)
        length[j] = sum(freq.values())
        for term in freq.keys() & vocab.keys():
            counts[vocab[term], j] = freq[term]
    n = (counts > 0).sum(axis=1)
    idf = np.log((len(docs) + 1) / (n + .5))
    matrix = 2.2 * idf[:, None] * counts / (counts + 1.2 * (.25 + .75 * length / length.mean()))
    return np.stack([sum(matrix[vocab[w]] * tf for w, tf in terms.items()) for terms in qs])


def complete(docs, queries, scores):
    groups = {}
    for j, document in enumerate(docs):
        groups.setdefault(document["page"], []).append(j)
    names = list(groups)
    if scores.shape != (len(queries), len(docs)) or not np.isfinite(scores).all():
        raise ValueError("unexpected score matrix")
    matrix = np.stack([scores[:, ids].max(axis=1) for ids in groups.values()], axis=1)
    results = {}
    for q, v in zip(queries, matrix, strict=True):
        order = np.argsort(-v, kind="stable")
        rank = {names[i]: j for j, i in enumerate(order, 1)}
        p, c = q["pos"][0], q["neg"][0]
        i, j = names.index(p), names.index(c)
        results[q["id"]] = dict(first=names[order[0]], expected=p, contrast=c,
                                expected_rank=rank[p], contrast_rank=rank[c],
                                expected_score=float(v[i]), contrast_score=float(v[j]),
                                win=bool(v[i] > v[j]), tie=bool(v[i] == v[j]))
    return results


def diagnose(folder):
    paths = [folder / "docs.jsonl", folder / "diag.jsonl"]
    docs, queries = [list(rows(f)) for f in paths]
    if len(docs) != 12367 or len(queries) != 20:
        raise ValueError("wrong diagnostic corpus")
    with gzip.open(SCORES) as stream:
        cached = np.load(stream, allow_pickle=False)
    return dict(inputs={p.name: digest(p) for p in [*paths, SCORES]},
                queries={q["id"]: q["text"] for q in queries},
                dense=complete(docs, queries, cached),
                bm25=complete(docs, queries, lexical(docs, queries)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pg", type=Path)
    print(json.dumps(diagnose(parser.parse_args().pg), ensure_ascii=False, indent=2))

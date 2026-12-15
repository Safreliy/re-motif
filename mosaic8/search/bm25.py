"""BM25 over exactly the indexed texts. PG page reduction follows dense retrieval."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import time

import numpy as np

from mosaic8.search.evaluate import read, rank


def tokens(text):
    return re.findall(r"\w+", text.casefold())


class BM25:
    """Inverted index of per-term scores using positive Robertson IDF."""
    def __init__(self, docs, k1=1.2, b=0.75):
        self.n = len(docs)
        postings = defaultdict(list)
        length = []
        for i,d in enumerate(docs):
            words = tokens(d["text"])
            length.append(len(words))
            for term,tf in Counter(words).items():
                postings[term].append((i,tf))
        norm = k1*(1-b+b*np.asarray(length)/max(1e-9,np.mean(length)))
        self.terms = {}
        for term, pairs in postings.items():
            ids, tf = np.asarray(pairs).T
            idf = np.log1p((self.n-len(ids)+0.5)/(len(ids)+0.5))
            self.terms[term] = (ids, idf*(1+k1)*tf/(tf+norm[ids]))

    def score(self,text):
        s = np.zeros(self.n, dtype=np.float64)
        for t in tokens(text):
            if t in self.terms:
                ids, values = self.terms[t]
                s[ids] += values
        return s


def evaluate_bm25(docs, queries, out):
    docs,queries = read(docs),read(queries)
    t = time.perf_counter()
    index = BM25(docs)
    ready = time.perf_counter()
    summary = rank(docs,queries,(index.score(q["text"]) for q in queries),out)
    return dict(summary,build_s=ready-t,query_and_export_s=time.perf_counter()-ready)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("docs", type=Path)
    parser.add_argument("queries", type=Path)
    parser.add_argument("out", type=Path)
    print(json.dumps(evaluate_bm25(**vars(parser.parse_args()))))

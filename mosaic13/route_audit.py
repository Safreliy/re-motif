"""Classify single-stage FFN graphs modulo permutations of summed ports."""
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import combinations
import argparse
import json
from pathlib import Path


def rank(matrix):
    """Exact column elimination on a small integer incidence matrix."""
    basis = {}
    for row in matrix:
        v = list(map(Fraction,row))
        for j in range(len(v)):
            val = v[j]
            if not val:
                continue
            if j not in basis:
                basis[j] = [a/val for a in v]
                break
            v = [a-val*b for a,b in zip(v,basis[j])]
    return len(basis)


def describe(routes, k):
    if not routes or not routes[0] or any(len(r)!=len(routes[0]) for r in routes):
        raise ValueError("nonrectangular graph")
    rows = [Counter(row) for row in routes]
    if any(not 0 <= b < k for row in rows for b in row):
        raise ValueError("address outside bank")
    incidence = [[r[b] for b in range(k)] for r in rows]
    counts = [sum(column) for column in zip(*incidence)]
    signatures = defaultdict(list)
    for b,column in enumerate(zip(*incidence)):
        if counts[b]:
            signatures[column].append(b)
    canonical = [sorted(r) for r in routes]
    distinct = len(set(map(tuple,canonical)))
    p = len(routes[0])
    overlap = [[sum((r&s).values()) for s in rows] for r in rows]
    hist = Counter(overlap[i][j] for i,j in combinations(range(len(routes)),2))
    return dict(canonical=canonical, distinct=distinct, counts=counts,
                rank=rank(incidence), overlap=overlap,
                intersections={str(i):hist[i] for i in range(p+1)},
                duplicate_slots=sum(p-len(row) for row in rows),
                identical_columns=[g for g in signatures.values() if len(g)>1],
                partial_overlap=sum(hist[i] for i in range(1,p)),
                identical_rows=hist[p])


def audit(path):
    events = [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines()]
    first,last = events[0],events[-1]
    if first["event"]!="start" or last["event"]!="end":
        raise ValueError("incomplete run")
    graph = last["graph"]
    if graph["kind"] in ("hier","flat"):
        raise ValueError("cannot permute across sequential stages")
    rows = graph["routes"]
    k = len(graph["counts"]) if "counts" in graph else max(max(r) for r in rows)+1
    result = describe(rows,k)
    if result["counts"]!=graph.get("counts",result["counts"]):
        raise ValueError("reported count mismatch")
    return dict(run=path.parent.name, seed=first["config"]["seed"],
                kind=graph["kind"], unchanged_endpoints=first["graph"]["routes"]==rows,
                **result)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs",type=Path,nargs="+")
    for path in parser.parse_args().logs:
        print(json.dumps(audit(path)))

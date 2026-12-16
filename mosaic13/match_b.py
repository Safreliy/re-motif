"""CPU feasibility only. Pure structural simulation. No input files."""
import random
import itertools
import json
from collections import Counter

OPS = "split split merge split prune split".split()
SEEDS = [17,29,43,61,73,89]
START = [(i+i//6)%6 for i in range(24)]


def targets(s, i):
    return (0,0,0,0,0,int(s == 17 and i >= 4))


def canonical(ids):
    # Unordered columns of the layer x address incidence matrix,
    # preserving multiplicities but ignoring physical ID and port order.
    return tuple(sorted(tuple(ids[i:i+4].count(a) for i in range(0,24,4)) for a in set(ids)))


def simulate(s,seed):
    rng = random.Random(seed)
    ids = START.copy()
    history = []
    for n,op in enumerate(OPS):
        groups = {a:[i for i,z in enumerate(ids) if z==a] for a in sorted(set(ids))}
        if op == "split":
            a,i,j = rng.choice([(a,i,j) for a in groups for i,j in itertools.combinations(groups[a],2)])
            b = min(set(range(8))-groups.keys())
            moved = [j]+[x for x in groups[a] if x not in (i,j) and rng.random()<.5]
        elif op == "merge":
            a,b = rng.choice(list(itertools.combinations(groups,2)))
            moved = groups[a]
        else:
            a = rng.choice(list(groups))
            b = rng.choice(sorted(groups.keys()-{a}))
            moved = groups[a]
        for x in moved:
            ids[x] = b
        if tuple(4-len(set(ids[x:x+4])) for x in range(0,24,4)) != targets(s,n):
            return None
        assert len(set(ids)) == [7,8,7,8,7,8][n]
        history.append((a,b,moved,tuple(ids)))
    return history


def probe(s):
    accepted = [(10000*s+j,h) for j in range(10000) if (h:=simulate(s,10000*s+j))]
    first,h = accepted[0]
    distinct = [len(set(v[i][3] for _,v in accepted)) for i in range(6)]
    counts = Counter(canonical(v[-1][3]) for _,v in accepted)
    return dict(seed=s,operation_seed=first,accepted=len(accepted),distinct_graphs=distinct,
                canonical_final=len(counts), modal_frequency=max(counts.values()), history=h)


if __name__ == "__main__":
    print(json.dumps([probe(s) for s in SEEDS]))

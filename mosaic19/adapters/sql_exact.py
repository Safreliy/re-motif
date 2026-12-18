"""Exact distribution of paired database bootstrap accuracy differences."""
from collections import Counter
from fractions import Fraction
import json
from pathlib import Path
import sys

from .sql_compare import compare


def interval(manifest,teacher,model):
    compare(manifest,teacher,model)
    a,b = [{d['id']:d['correct'] for d in r['rows']} for r in (teacher,model)]
    groups = {}
    for task in manifest['tasks']:
        i = task['id']
        groups.setdefault(task['db_sha256'],[]).append(b[i]-a[i])
    units = Counter((len(g),sum(g)) for g in groups.values())
    states = {(0,0):1}
    for _ in groups:
        new = Counter()
        for (n,d),k in states.items():
            for (m,v),weight in units.items():
                new[n+m,d+v] += k*weight
        states = new
    total = len(groups)**len(groups)
    assert sum(states.values())==total
    dist = Counter()
    for (n,d),k in states.items():
        dist[Fraction(100*d,n)] += k
    def quantile(q):
        count = 0
        for x,k in sorted(dist.items()):
            count += k
            if count*40>=total*q:
                return float(x)
    return [quantile(1),quantile(39)]


if __name__=='__main__':
    manifest = json.loads(Path(sys.argv[1]).read_bytes())
    runs = json.loads(Path(sys.argv[2]).read_bytes())['sql']
    for k,v in runs.items():
        print(k,interval(manifest,runs['teacher'],v))

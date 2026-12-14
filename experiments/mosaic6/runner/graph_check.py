"""CUDA Graph vs eager paired training on all development paths."""
from statistics import median
import gzip,json,sys
rows=[json.loads(s) for s in gzip.open(sys.argv[1])]
assert len(rows)==48
def key(r):
    return (r['seed'],r['inner'],r['order'],r['pos'],r['task'])
pairs={key(r):r for r in rows if r['recipe']==0}
right={key(r):r for r in rows if r['recipe']==1}
assert len(pairs)==24 and pairs.keys()==right.keys()
fields='batch_sha aug_sha head_sha pt_sha npz_sha predictions choice matrix accuracy'.split()
stats={k:sum(r[k]==right[id][k] for id,r in pairs.items()) for k in fields}
print(stats)
for inner in ('silu','identity'):
    times=[median(r['times'][-1] for r in g.values() if r['inner']==inner) for g in (pairs,right)]
    print(inner,times,times[0]/times[1])
assert min(stats.values())==24

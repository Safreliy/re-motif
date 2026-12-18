"""DP6 m8 to m8q2 transitions, byte counts and calibration energy."""
import json
import statistics
import sys
from pathlib import Path
from collections import Counter
from domain_audit import audit
from route_coverage import check


def compare(root):
    stats = audit(root,include_floor=True)
    def read(name):
        return json.loads((root/(name+'.json')).read_bytes())
    plans = ['m8','m8q2']
    original,floor = [read('dp_plan_'+k) for k in plans]
    pairs = [list(zip(original[str(i)],floor[str(i)])) for i in range(40)]
    counts = Counter(p for row in pairs for p in row)
    assert sum(counts.values())==10240
    matrix = {a:{b:counts[a,b] for b in range(2,7)} for a in (0,2,3,4,5,6)}
    energy = read('energy_domain')
    shares = {}
    for domain,blocks in [('technical4',['t4']),('books4',['prose']),('technical8',['t4','t4extra'])]:
        by_layer = []
        for i,row in enumerate(pairs):
            w = list(map(sum,zip(*(energy[b]['energy'][i] for b in blocks))))
            by_layer.append([sum(w),sum(y for y,(a,b) in zip(w,row) if a==0),
                             sum(y for y,(a,b) in zip(w,row) if a>b)])
        shares[domain] = {group:dict(mean_layer=statistics.mean(r[j]/r[0] for r in by_layer),
                                     pooled=sum(r[j] for r in by_layer)/sum(r[0] for r in by_layer))
                          for j,group in enumerate(('restored','lowered'),1)}
    return dict(payload={k:stats[k]['bytes'] for k in plans},from_to=matrix,
                restored=sum(matrix[0].values()),lowered=sum(n for (a,b),n in counts.items() if a>b),
                energy_share=shares,dev=check(root))


if __name__=='__main__':
    print(json.dumps(compare(Path(sys.argv[1])),indent=2))

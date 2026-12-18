"""Compare two initializations in B pilot via exhaustive paired document resampling."""
import csv
import itertools
import json
import statistics
import sys
from pathlib import Path


def compare(root,k):
    prefix = f'bank_L00_K{k:03d}_S2_R0'
    a,b = [json.loads((root/f'{prefix}{tag}_n64_s1901.json').read_text()) for tag in ('_A','')]
    assert a['inputs']==b['inputs']
    assert a['args']['geometry'] and not b['args']['geometry']
    keys = (set(a['args']) | set(b['args'])) - {'geometry'}
    assert all(a['args'].get(t)==b['args'].get(t) for t in keys)
    for phase in ('pruned','initial','trained'):
        x,y = a[phase]['docs'],b[phase]['docs']
        assert x.keys()==y.keys() and len(x)==4
        for i,name in [(0,'expert'),(2,'moe')]:
            def ratio(data,indices):
                return sum(data[j][i] for j in indices)/sum(data[j][i+1] for j in indices)
            diffs = [ratio(x,g)-ratio(y,g) for g in itertools.product(x,repeat=len(x))]
            q = statistics.quantiles(diffs,n=1000,method='inclusive')
            yield dict(K=k,phase=phase,target=name,geometry=ratio(x,x),energy=ratio(y,y),
                       delta=ratio(x,x)-ratio(y,y),lo=q[24],hi=q[974],
                       wins=sum(ratio(x,[j])<ratio(y,[j]) for j in x),
                       common_centers=len(set(a['centers']) & set(b['centers'])))


if __name__=='__main__':
    rows = [r for k in (32,64) for r in compare(Path(sys.argv[1]),k)]
    writer = csv.DictWriter(sys.stdout,fieldnames=list(rows[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)

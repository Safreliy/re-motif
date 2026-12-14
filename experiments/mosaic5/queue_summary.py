"""Validation-only summary across whole plans."""
import json,sys,statistics
from pathlib import Path
for p in sys.argv[1:]:
    rows=[json.loads(f.read_bytes()) for f in Path(p).glob('*.json')]
    for r in rows:
        if r['method']=='source':
            print(r['id'],r['seconds'],[g['accepted'] for g in r['lineage']])
    for m in sorted(set(r['method'] for r in rows)-{'source'}):
        for t in ('c10','c11','all'):
            sample=[r for r in rows if r['method']==m and (r['task']==t or t=='all')]
            if sample:
                print(m,t,len(sample),{k:round(statistics.mean(r[k] for r in sample)*100,3)
                                      for k in ('acc','soft_acc','changed') if k in sample[0]})

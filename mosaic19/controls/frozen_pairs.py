"""Recompute paired test contrasts from published job 333 metrics only."""
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import random
import sys


def audit(path):
    raw = path.read_bytes()
    assert hashlib.sha256(raw).hexdigest()=='22292c6b26613f7adeedb7170759c6b1aa36294da071f87e6c7139832c0a6d7c'
    log = json.loads(raw)
    assert log['split']=='test'
    for name,rows in [('tech',log['rows']),('prose',log['prose']['rows'])]:
        assert len(rows)==len({r['id'] for r in rows})==(16 if name=='tech' else 4)
        assert all(r['metrics'][k]['targets']==255 for r in rows for k in ('b7','m8','t4'))
        if name=='tech':
            groups = [sorted((i for i,r in enumerate(rows) if r['domain']==g),
                             key=lambda i:rows[i]['id']) for g in ('docs','python')]
            assert list(map(len,groups))==[5,11]
            rng = random.Random(1919)
            samples = [[rng.choice(g) for g in groups for _ in g] for _ in range(5000)]
            bounds = 125,4874
        else:
            samples = list(itertools.product(range(4),repeat=4))
            bounds = 6,249
        for key in ('b7','m8'):
            def diffs(field):
                return [(r['metrics'][key][field]-r['metrics']['t4'][field])/255 for r in rows]
            delta = diffs('nll')
            def pct(ids):
                return 100*math.expm1(math.fsum(delta[i] for i in ids)/len(ids))
            vals = sorted(map(pct,samples))
            yield dict(candidate=key,reference='t4',domain=name,growth_pct=pct(range(len(rows))),
                       lo=vals[bounds[0]],hi=vals[bounds[1]],wins=sum(x<0 for x in delta),
                       delta_kl_vs_teacher=math.fsum(diffs('kl_sum'))/len(rows))


if __name__=='__main__':
    results = list(audit(Path(sys.argv[1])))
    if len(sys.argv)>2:
        with open(sys.argv[2]) as f:
            actual = {(r['candidate'],r['domain']):r for r in csv.DictReader(f) if r['reference']=='t4'}
        for row in results:
            check = actual[row['candidate'],row['domain']]
            for k in ('growth_pct','lo','hi','delta_kl_vs_teacher'):
                field = 'exact_'+k if row['domain']=='prose' and k in ('lo','hi') else k
                assert abs(float(check[field])-row[k])<1e-10
    out = csv.DictWriter(sys.stdout,fieldnames=list(results[0]),lineterminator='\n')
    out.writeheader()
    out.writerows(results)

"""Paired DP6 dev audit, plans and per-book influence, job 308."""
import csv
import hashlib
from itertools import combinations, product
import json
import math
from pathlib import Path
import sys
from .bootstrap import paired
from .verify_network import verify, require


def audit(base,update):
    path = update/'network_domain.json'
    verify(path,fallback=base)
    d = json.loads(path.read_bytes())
    ref = json.loads((update/'network_dp176.json').read_bytes())
    for name in ('t4','t8','m8'):
        suffix = '' if name=='t4' else '_'+name
        require(d['configs'][name]=={str(i):dict(dp=6,subset=name) for i in range(40)},'configuration')
        for field,stem in [('plan_sha256','dp_plan'),('metadata_sha256','dp_calibration')]:
            raw = (update/(stem+suffix+'.json')).read_bytes()
            require(hashlib.sha256(raw).hexdigest()==d['domain_plans'][name][field],stem)
    for domain,x,y,n in [('technical',d,ref,17),('prose',d['prose'],ref['prose'],4)]:
        require(len(x['rows'])==n,'size')
        for a,b in zip(x['rows'],y['rows'],strict=True):
            require(a['id']==b['id'] and a['token_sha256']==b['token_sha256'],'tokens')
            for j,k in [('teacher','teacher'),('t4','dp6')]:
                require(a['metrics'][j]==b['metrics'][k],'teacher or t4 replay')
        for src,dst in combinations(('teacher','t4','t8','m8'),2):
            pairs = []
            for r in x['rows']:
                a,b = [r['metrics'][k] for k in (src,dst)]
                require(a['targets']==b['targets']==255,'mask')
                pairs.append(dict(id=r['id'],domain=r['domain'],targets=255,nll_t=a['nll'],nll_s=b['nll'],
                                  kl_sum_t=a['kl_sum'],kl_sum_s=b['kl_sum']))
            p = paired(pairs)
            vals = {r['id']:r['nll_s']-r['nll_t'] for r in pairs}
            def mean(ids):
                return math.fsum(vals[i] for i in ids)/(255*len(ids))
            base_row = [domain,src,dst,n,p['point']['ppl_t'],p['point']['ppl_s'],mean(vals),
                        p['point']['growth_pct'],*p['ci95']['growth_pct'],p['point']['delta_kl_vs_teacher']]
            if domain=='technical':
                yield base_row+['']*7
                continue
            draws = sorted(100*math.expm1(mean(draw)) for draw in product(vals,repeat=4))
            for i,v in vals.items():
                loo = mean(vals.keys()-{i})
                yield base_row+[draws[6],draws[249],i,v,v/255,loo,100*math.expm1(loo)]


if __name__=='__main__':
    rows = list(audit(Path(sys.argv[1]),Path(sys.argv[2])))
    w = csv.writer(sys.stdout,lineterminator='\n')
    w.writerow(('domain reference candidate docs ppl_ref ppl_candidate delta_nats_per_token growth_pct lo95 hi95 '
                'delta_teacher_kl exact_lo95 exact_hi95 book_id book_delta_nll book_delta_per_token '
                'loo_delta_per_token loo_growth_pct').split())
    w.writerows(rows)

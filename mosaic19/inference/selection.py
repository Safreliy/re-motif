"""Recompute #5295 and #5301 from public dev receipts before the single DP run."""
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import sys
from .frozen import PLANS, PLAN_BYTES, plan_file
from .network_audit import resolve, validate
from .hot_pair import compare


def select_dp(roots):
    run = json.loads(resolve(roots,'network_m12.json').read_bytes())
    ratios = {}
    for name in PLANS:
        info = run['domain_plans'][name]
        plan_file(name,resolve(roots,f'dp_plan_{name}.json').parent)
        meta = resolve(roots,f'dp_calibration_{name}.json')
        assert hashlib.sha256(meta.read_bytes()).hexdigest() == info['metadata_sha256']
        assert info['plan_sha256']==PLANS[name] and info['payload']==PLAN_BYTES[name]
        assert info['payload']*3 <= 32220119040
        ratios[name] = []
        for group,n in [(run,17),(run['prose'],4)]:
            rows = [r['metrics'] for r in group['rows']]
            assert len(rows)==n and all(r['teacher']['targets']==r[name]['targets']==255 for r in rows)
            ratios[name].append(sum(Fraction(r[name]['nll'])-Fraction(r['teacher']['nll'])
                                    for r in rows)/(n*255))
    return min(ratios,key=lambda k:(max(ratios[k]),k!='m8')), {
        k: [math.exp(r) for r in values] for k,values in ratios.items()}


def selection(roots):
    dp, ratios = select_dp(roots)
    hot = 'ordered176compacthot'
    metrics = compare(roots,'ordered176compact',hot)
    trials = list(validate(resolve(roots,f'infer_{hot}.jsonl'),roots))
    fits = [s['context'] for s in trials if s['complete'] and s['n']==3
            and s['cpu']==s['cache_cpu']==0 and s['cache_cuda']>0] == [64,2048,8192]
    use_hot = fits and all(metrics['growth_pct'][k]<0 for k in ('pilot','prose'))
    return dict(dp=dp,plan_sha256=PLANS[dp],ratios=ratios,all_cuda=fits,hot=use_hot,metrics=metrics)


if __name__ == '__main__':
    print(json.dumps(selection(tuple(map(Path,sys.argv[1:]))),indent=2))

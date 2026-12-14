"""Cross-check the operator's free-stage estimates against all raw paired traces."""
import json
import sys
from pathlib import Path
from collections import defaultdict
import numpy as np
from audit_controls import timing, summarize
from audit_splits import require


def check(root):
    pairs = json.loads((root / 'free-estimates.json').read_bytes())
    groups = defaultdict(lambda: defaultdict(list))
    seen = set()
    for r in pairs:
        plan, fid, mid = r['plan'], r['id'], r['paired']
        main = plan.replace('v', 'm')
        require((plan, fid) not in seen, 'duplicate proxy')
        seen.add((plan, fid))
        a, b = root/main/mid, root/plan/fid
        obs, free = [json.loads(f.with_suffix('.json').read_bytes()) for f in (a,b)]
        require(obs['method']=='frequency' and free['method']=='free', 'wrong pair')
        for field in ('task','support','bank','k','source','counts','steps','n'):
            require(obs[field]==free[field], 'proxy mismatch '+field)
        with np.load(a.with_suffix('.npz')) as x, np.load(b.with_suffix('.npz')) as y:
            diff = [k for k in ('support_id','example_id','route_history') if not np.array_equal(x[k],y[k])]
        ta,tb = [json.loads((root/(name+'.env.json')).read_bytes())['files']['trainer.py']
                 for name in (main,plan)]
        z = timing(obs,free,ta==tb,diff)
        require(bool(r['mismatch'])==bool(z['excluded']), 'eligibility')
        require(r['steps']==[free['steps'],free['extra']], 'step count')
        require(r['presentations']==[128*n for n in r['steps']], 'presentations')
        require(r['total_fit_s']==z['total'], 'fit seconds')
        require(r['estimated_stage1_s']==z['proxy'], 'proxy')
        residual = z['total']-z['proxy'] if z['proxy'] is not None else None
        require(r['estimated_stage2_s']==residual, 'residual')
        dataset = 'c10' if obs['task']=='c10all' else 'c100'
        k = 'K'+str(obs['k']) if obs['k'] else 'full'
        groups[k][dataset].append(z)
    out = {}
    for k,domains in groups.items():
        require(set(domains)==({'c10'} if k=='K500' else {'c100','c10'}), 'missing domain')
        out[k] = {}
        for d,rows in domains.items():
            require(len(rows)==(8 if d=='c100' else 1)*5*(1 if k=='full' else 3), 'incomplete block')
            out[k][d] = summarize(rows)
    return out


if __name__=='__main__':
    print(json.dumps(check(Path(sys.argv[1])), indent=2,sort_keys=True))

"""Bind routed-only K176 network dev scores to the capture and compare with mixed138."""
from pathlib import Path
import hashlib
import json
import math
import sys
from .bootstrap import paired
from .verify_network import verify, require


def compare(rows):
    pairs = []
    for r in rows:
        a,b = (r['metrics'][key] for key in ('mixed40','bank40'))
        pairs.append(dict(id=r['id'],domain=r['domain'],targets=a['targets'],
                          nll_t=a['nll'],nll_s=b['nll']))
    result = paired(pairs)
    result['bank_wins'] = sum(p['nll_s']<p['nll_t'] for p in pairs)
    loo = []
    for p in pairs:
        kept = [q for q in pairs if q['id']!=p['id']]
        loo.append(100*math.expm1(math.fsum(q['nll_s']-q['nll_t'] for q in kept)
                                  /sum(q['targets'] for q in kept)))
    result['loo_growth_range_pct'] = [min(loo),max(loo)]
    return result


def check(root):
    path = root/'network_full176.json'
    raw = path.read_bytes()
    d = json.loads(raw)
    banks = json.loads((root/'banks_all_K176_q4x131_0_40.json').read_bytes())
    require(set(banks)==set(map(str,range(40))), 'layers')
    require(d['configs']['bank40']=={i:b['path'] for i,b in banks.items()}, 'bank paths')
    require(len(d['sha256'])==40 and d['sha256']=={b['path']:b['sha256'] for b in banks.values()}, 'bank SHA')
    require(d['configs']['mixed40']=={i:dict(bits=2,upgrade=138) for i in banks}, 'mixed138')
    require(hashlib.sha256((root/'energy.json').read_bytes()).hexdigest()==d['energy_sha256'], 'energy SHA')
    smoke = json.loads((root/'network_pilot.json').read_bytes())
    require(len(smoke['rows'])==2,'smoke size')
    for a,b in zip(smoke['rows'],d['rows']):
        require(a['token_sha256']==b['token_sha256'] and
                a['metrics']['teacher']==b['metrics']['teacher'],'teacher stability')
    out = verify(path)
    require(len(d['rows'])==17 and len(d['prose']['rows'])==4, 'dev size')
    groups = {'technical':d['rows'],'prose':d['prose']['rows']}
    for row in d['rows']:
        groups.setdefault(row['domain'],[]).append(row)
    out['bank_vs_mixed'] = {k:compare(v) for k,v in groups.items()}
    out['network_sha256'] = hashlib.sha256(raw).hexdigest()
    return out


if __name__=='__main__':
    print(json.dumps(check(Path(sys.argv[1])),indent=2,allow_nan=False))

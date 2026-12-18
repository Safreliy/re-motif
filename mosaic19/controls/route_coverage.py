"""Aggregate excluded assignments and routing probabilities on the m8 dev run."""
import json
import hashlib
from pathlib import Path
import sys


def aggregate(routes):
    assert set(routes)==set(map(str,range(40)))
    assert all(len(layer)==21 for layer in routes.values())
    result = {}
    for name,start,end in [('technical',0,17),('prose',17,21)]:
        values = [x for layer in routes.values() for x in layer[start:end]]
        assert all(v['routes']==2048 and 0<=v['excluded_mass']<=v['mass'] for v in values)
        row = {k:sum(v[k] for v in values) for k in ('routes','excluded','mass','excluded_mass')}
        row['covered_routes'] = 1-row['excluded']/row['routes']
        row['covered_mass'] = 1-row['excluded_mass']/row['mass']
        result[name] = row
    return result


def check(root):
    src = json.loads((root/'network_domain.json').read_bytes())
    plan = hashlib.sha256((root/'dp_plan_m8.json').read_bytes()).hexdigest()
    assert src['domain_plans']['m8']['plan_sha256']==plan
    assert [x['id'] for x in src['rows']]==list(range(300000,300017))
    assert [x['id'] for x in src['prose']['rows']]==list(range(350000,350004))
    result = dict(plan=plan,m8=aggregate(src['m8_routes']))
    path = root/'network_m8q2.json'
    if path.exists():
        extra = json.loads(path.read_bytes())
        assert extra['m8_routes']==src['m8_routes']
        for key in ('m8','m8q2'):
            assert extra['domain_plans'][key]['plan_sha256']==hashlib.sha256((root/f'dp_plan_{key}.json').read_bytes()).hexdigest()
        for a,b in [(src,extra),(src['prose'],extra['prose'])]:
            assert [(x['id'],x['token_sha256']) for x in a['rows']]==[(x['id'],x['token_sha256']) for x in b['rows']]
        result['teacher'] = aggregate(extra['teacher_routes_to_m8_zero'])
    return result


if __name__=='__main__':
    print(json.dumps(check(Path(sys.argv[1])),indent=2))

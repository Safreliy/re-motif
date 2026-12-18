"""Paired dev audit of compact+hot runs 328 and 331 against plan 308."""
import hashlib
import itertools
import json
import math
from pathlib import Path
import random
import sys


def audit(root):
    base = json.loads((root/'network_domain.json').read_bytes())
    raw = (root/'dp_plan_m8.json').read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    plan = json.loads(raw)
    assert set(plan)==set(map(str,range(40))) and all(len(x)==256 for x in plan.values())
    size = sum(393216*q+49153 for layer in plan.values() for q in layer if q)
    out = dict(sha256=sha,bytes=size)
    logs = []
    for tag,pid in [('ordered176compacthot',34024),('dp6_m8_compacthot',18260)]:
        rows = [json.loads(line) for line in (root/f'infer_{tag}.jsonl').read_bytes().splitlines()]
        def event(name):
            return [r for r in rows if r['event']==name]
        assert {r['pid'] for r in rows}=={pid}
        assert [r['layer'] for r in event('layer')]==list(range(40))
        loaded, = event('loaded')
        assert loaded['registered_cpu']==loaded['ple_cpu_bytes']==0
        args = event('start')[0]['args']
        hot = event('hot_rows')
        out[tag+'_hot_sha'] = [r['rows_sha256'] for r in hot]
        common = ({k:v for k,v in args.items() if k not in ('dp','bank','dp_plan','tag')},
                  loaded['registered_cuda']-loaded['experts_bytes'])
        if logs:
            assert common==previous
            assert args['dp_plan']=='m8'
            assert sha==event('dp_plan')[0]['sha256']==base['domain_plans']['m8']['plan_sha256']
            assert size==loaded['experts_bytes']==base['domain_plans']['m8']['payload']
        else:
            assert args['bank']=='K176_S2_R0_all_q4x131'
            previous = common
        docs = {r['id']:r for r in event('dev')}
        assert len(docs)==len(event('dev'))==21
        logs.append(docs)
        out[tag] = dict(cuda=loaded['registered_cuda'],experts=loaded['experts_bytes'],sql=event('sql')[0]['correct'])
    for domain,ref in [('technical',base['rows']),('books',base['prose']['rows'])]:
        ids = [r['id'] for r in ref]
        for r in ref:
            for log in logs:
                d = log[r['id']]
                assert d['token_sha256']==r['token_sha256'] and d['targets']==255
        def score(draw):
            n = 255*len(draw)
            a,b = [math.fsum(log[i]['nll'] for i in draw)/n for log in logs]
            return (100*math.expm1(b-a),100*sum(logs[1][i]['correct']-logs[0][i]['correct'] for i in draw)/n)
        if domain=='books':
            samples = itertools.product(ids,repeat=4)
        else:
            groups = [sorted(r['id'] for r in ref if r['domain']==g) for g in sorted({r['domain'] for r in ref})]
            rng = random.Random(1919)
            samples = ([rng.choice(g) for g in groups for _ in g] for _ in range(5000))
        values = list(map(score,samples))
        row = dict(ppl=[math.exp(math.fsum(log[i]['nll'] for i in ids)/(255*len(ids))) for log in logs],
                   m8_wins=sum(score([i])[0]<0 for i in ids))
        for j,key in enumerate(('ppl_pct','top1_pp')):
            v = sorted(s[j] for s in values)
            row[key] = [score(ids)[j],v[round(.025*(len(v)-1))],v[round(.975*(len(v)-1))]]
        out[domain] = row
    return out


if __name__=='__main__':
    print(json.dumps(audit(Path(sys.argv[1])),indent=2))

"""Four-way paired log-loss contrasts, descriptive of the actual execution paths."""
import csv
import json
import math
import random
from pathlib import Path
import sys
from .verify_network import verify, require
from .nll_steps import stages


def estimate(rows,values):
    groups = {}
    for r in rows:
        groups.setdefault(r['domain'],[]).append(r['id'])
    groups = [sorted(groups[d]) for d in sorted(groups)]
    rng = random.Random(1919)
    def score(draw):
        return math.fsum(values[i] for i in draw)/(255*len(draw))
    draws = sorted(score([rng.choice(g) for g in groups for _ in g]) for _ in range(5000))
    point = score(sum(groups,[]))
    low,high = draws[125],draws[4874]
    return [point,low,high,*(100*math.expm1(x) for x in (point,low,high)),
            sum(values[r['id']]>0 for r in rows)]


def check(base,update):
    def source(name):
        return update/name if (update/name).exists() else base/name
    path = source('network_ple.json')
    verify(path,fallback=base)
    d = json.loads(path.read_bytes())
    require(d['configs']=={f'ple_q{b}':{'1':{'ple':b}} for b in (1,2)},'unexpected variant')
    ref = json.loads(source('network_dp176.json').read_bytes())
    # stages verifies network SHA, both inference configs, bank hashes and per-doc scores.
    require(len(list(stages(base,update,'chosen')))==8,'K176 pair')
    packed = []
    for b in (0,1):
        events = [json.loads(line) for line in source(f'infer_chosenple{b}.jsonl').read_bytes().splitlines()]
        packed.append({e['id']:e for e in events if e['event']=='dev'})
    groups = {'technical':d['rows'],'prose':d['prose']['rows']}
    values = {}
    for r in d['rows']:
        groups.setdefault(r['domain'],[]).append(r)
    for a,b in [(d,ref),(d['prose'],ref['prose'])]:
        for r,t in zip(a['rows'],b['rows'],strict=True):
            i = r['id']
            require(i==t['id'] and r['metrics']['teacher']==t['metrics']['teacher'],'teacher replay')
            x,y = [s[i] for s in packed]
            require(r['token_sha256']==x['token_sha256']==y['token_sha256'],'tokens')
            require(r['metrics']['teacher']['targets']==x['targets']==y['targets']==255,'mask')
            teacher,q1,q2 = [r['metrics'][k]['nll'] for k in ('teacher','ple_q1','ple_q2')]
            for key,v in dict(q1=q1-teacher,q2=q2-teacher,packed_q1=y['nll']-x['nll'],
                              interaction=(y['nll']-x['nll'])-(q1-teacher)).items():
                values.setdefault(key,{})[i] = v
    for domain,rows in groups.items():
        for key,data in values.items():
            yield [domain,key,len(rows),*estimate(rows,data)]


if __name__=='__main__':
    rows = list(check(Path(sys.argv[1]),Path(sys.argv[2])))
    w = csv.writer(sys.stdout,lineterminator='\n')
    w.writerow('domain contrast docs delta_nats lo95 hi95 ratio_change_pct lo_pct hi_pct positive_docs'.split())
    w.writerows(rows)

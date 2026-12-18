"""Paired differences between B7 and its DP6 control on a common network run."""
import hashlib
import itertools
import json
import math
from pathlib import Path
import random
import sys


def score(rows):
    n = sum(row['metrics']['dp6']['targets'] for row in rows)
    def diff(field):
        return math.fsum(row['metrics']['b7'][field]-row['metrics']['dp6'][field]
                         for row in rows)/n
    return dict(relative_ppl_pct=100*math.expm1(diff('nll')),
                teacher_kl_delta=diff('kl_sum'),top1_delta_pp=100*diff('correct'))


def compare(rows,prose):
    n = 4 if prose else 17
    assert len(rows)==len({r['id'] for r in rows})==n
    assert all(r['metrics']['dp6']['targets']==r['metrics']['b7']['targets']==255 for r in rows)
    if prose:
        draws = itertools.product(rows,repeat=4)
        bounds = (6,249)
    else:
        strata = [sorted((r for r in rows if r['domain']==k),key=lambda r:r['id'])
                  for k in sorted({r['domain'] for r in rows})]
        rng = random.Random(1919)
        draws = ([rng.choice(g) for g in strata for _ in g] for _ in range(5000))
        bounds = (125,4874)
    samples = [score(draw) for draw in draws]
    point = score(rows)
    intervals = {}
    for name in point:
        values = sorted(s[name] for s in samples)
        intervals[name] = [values[i] for i in bounds]
    return dict(n=n,draws=len(samples),point=point,ci95=intervals,
                b7_ppl_wins=sum(score([row])['relative_ppl_pct']<0 for row in rows))


def audit(root):
    f = json.loads((root/'network_dp176.json').read_bytes())
    for file,k in [('dp_plan','dp_sha256'),('dp_calibration','dp_calibration_sha256')]:
        assert hashlib.sha256((root/(file+'.json')).read_bytes()).hexdigest()==f[k]
    plan = json.loads((root/'dp_plan.json').read_bytes())
    cal = json.loads((root/'dp_calibration.json').read_bytes())
    total = 0
    for i in range(40):
        k = str(i)
        assert f['configs']['dp6'][k]=={'dp':6}
        path = f['configs']['b7'][k]
        bank = json.loads((root/f'bank_L{i:02}_B7.json').read_bytes())
        assert bank['sha256']==f['sha256'][path]
        info = bank['dp_plan']
        assert info['calibration_sha256']==cal[k]['calibration_sha256']
        bits = [0]*256
        for start,stop,q in info['ranges']:
            for j in info['centers'][start:stop]:
                assert not bits[j]
                bits[j] = q
        assert bits==plan[k]==cal[k]['bits']
        assert info['weight_bytes']+len(info['centers'])==cal[k]['payload']
        total += len(info['centers'])
    return dict(plan_sha=f['dp_sha256'],matched_experts=total,matched_layers=40,
                technical=compare(f['rows'],False),prose=compare(f['prose']['rows'],True))


if __name__=='__main__':
    print(json.dumps(audit(Path(sys.argv[1])),indent=2,allow_nan=False))

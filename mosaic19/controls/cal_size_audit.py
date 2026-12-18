"""Paired stratified bootstrap for DP6 calibration size, fixed dev documents."""
from pathlib import Path
import json
import random
import sys


def audit(root):
    docs = json.loads((root/'pilot.json').read_bytes())['docs']
    ids = list(map(str,range(300000,300017)))
    groups = {}
    for doc in docs:
        if doc['split']=='dev':
            groups.setdefault(doc['domain'],[]).append(str(doc['id']))
    assert sorted(sum(groups.values(),[]))==ids
    strata = [sorted(groups[k]) for k in sorted(groups)]
    rng = random.Random(1919)
    samples = [[rng.choice(g) for g in strata for _ in g] for _ in range(5000)]
    result = {}
    for layer,row in json.loads((root/'dp_cal_size.json').read_bytes()).items():
        def score(name,sample):
            data = row[name]['docs']
            return sum(data[i][2] for i in sample)/sum(data[i][3] for i in sample)
        def delta(sample):
            return score('cal17',sample)-score('cal4',sample)
        out = {}
        for name in ('cal4','cal17'):
            r = row[name]
            assert sorted(r['docs'])==ids and r['routes']==34816
            assert abs(score(name,ids)-r['moe_nmse'])<1e-7
            assert abs(r['energy_fraction']-r['missed_energy']/r['energy'])<1e-7
            out[name] = {k:r[k] for k in ('moe_nmse','missed','energy_fraction','packed_bytes')}
        assert all(row['cal4']['docs'][i][3]==row['cal17']['docs'][i][3] for i in ids)
        values = sorted(map(delta,samples))
        result[layer] = dict(**out,delta=delta(ids),ci95=[values[125],values[4874]],
                             first4=delta(ids[:4]),remaining13=delta(ids[4:]))
    return result


if __name__=='__main__':
    print(json.dumps(audit(Path(sys.argv[1])),indent=2))

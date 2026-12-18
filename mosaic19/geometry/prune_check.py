"""Check energy-pruning control and compute paired routed NMSE on fixed dev."""
import json
import math
from pathlib import Path
import random
import sys


def audit(root):
    def read(name):
        return json.loads((root/f'{name}.json').read_text())
    prune,geo,size = map(read,('prune_L20','extend_L20','size20'))
    assert prune['inputs']==geo['inputs']
    for row,key in zip(prune['inputs'],('pilot_calibration','calibration','dev')):
        assert row['sha256']==size['inputs'][key]['sha']
    a,b = prune['runs']
    pilot = read('bank_L20_K176_S2_R0_all_q4x131')
    assert set(a['centers'])==set(pilot['centers'])
    assert all(len(set(r['centers']))==176 for r in (a,b))
    assert all(math.isclose(r['coverage_by_energy'],r['coverage']) for r in geo['maps']['176'].values())
    x,y = a['docs'],b['docs']
    ids = sorted(x)
    assert len(ids)==17 and x.keys()==y.keys() and all(x[i][1]==y[i][1] for i in ids)
    groups = {}
    for row in read('network_full176')['rows']:
        groups.setdefault(row['domain'],[]).append(str(row['id']))
    assert sorted(sum(groups.values(),[]))==ids
    strata = [sorted(groups[k]) for k in sorted(groups)]
    def score(sample):
        denominator = sum(x[i][1] for i in sample)
        before,after = (sum(z[i][0] for i in sample)/denominator for z in (x,y))
        return dict(cal4=before,cal17=after,delta=after-before)
    pilot_diff = pilot['pruned']['moe_nmse'] - score(ids[:4])['cal4']
    rng = random.Random(1919)
    diffs = sorted(score([rng.choice(g) for g in strata for _ in g])['delta'] for _ in range(5000))
    return dict(pilot_B_minus_saved=pilot_diff,pilot_B_identity=pilot['identity']['moe_nmse'],dev17=score(ids),first4=score(ids[:4]),other13=score(ids[4:]),
                ci95=[diffs[125],diffs[4874]],wins=sum(y[i][0]<x[i][0] for i in ids),
                shared=len(set(a['centers'])&set(b['centers'])),
                strata={k:len(v) for k,v in groups.items()})


if __name__=='__main__':
    print(json.dumps(audit(Path(sys.argv[1])),indent=2))

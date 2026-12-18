"""B7 vs DP6 on matched documents. KL differences use the same teacher."""
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import sys


def compare(rows):
    groups = {}
    for row in sorted(rows, key=lambda r: r['id']):
        dp, bank = (row['metrics'][k] for k in ('dp6', 'b7'))
        assert dp['targets'] == bank['targets'] > 0
        groups.setdefault(row['domain'], []).append(row)
    assert len({r['id'] for r in rows}) == len(rows)

    def score(sample):
        n = sum(r['metrics']['dp6']['targets'] for r in sample)
        def diff(key):
            return math.fsum(r['metrics']['b7'][key] - r['metrics']['dp6'][key]
                             for r in sample) / n
        return dict(ppl_growth_pct=100*math.expm1(diff('nll')),
                    delta_kl_from_teacher=diff('kl_sum'), delta_acc_pp=100*diff('correct'))

    rng = random.Random(1919)
    strata = [groups[k] for k in sorted(groups)]
    samples = [score([rng.choice(g) for g in strata for _ in g]) for _ in range(5000)]
    point = score(rows)
    ci = {}
    for k in point:
        values = sorted(s[k] for s in samples)
        ci[k] = [values[125], values[4874]]
    return dict(docs=len(rows), point=point, ci95=ci,
                ppl_wins=sum(score([r])['ppl_growth_pct'] < 0 for r in rows))


def main(root):
    run = json.loads((root/'network_dp176.json').read_bytes())
    for key, name in [('dp_sha256','dp_plan'), ('dp_calibration_sha256','dp_calibration')]:
        assert run[key] == sha256((root/(name+'.json')).read_bytes()).hexdigest()
    plans = json.loads((root/'dp_plan.json').read_bytes())
    manifest = json.loads((root/'banks_B7_0_40.json').read_bytes())
    assert len(plans) == len(manifest) == 40
    for i in range(40):
        k = str(i)
        log = json.loads((root/f'bank_L{i:02}_B7.json').read_bytes())
        assert run['configs']['dp6'][k] == {'dp': 6}
        path = run['configs']['b7'][k]
        assert path == manifest[k]['path'] == log['path']
        assert run['sha256'][path] == manifest[k]['sha256'] == log['sha256']
        layout = log["dp_plan"]
        assert layout["centers"] == log["centers"]
        rebuilt = [0]*256
        for lo, hi, bits in layout["ranges"]:
            for expert in layout["centers"][lo:hi]:
                assert rebuilt[expert] == 0
                rebuilt[expert] = bits
        assert plans[k] == rebuilt
    assert len(run['rows']) == 17 and len(run['prose']['rows']) == 4
    print(json.dumps(dict(tech=compare(run['rows']), prose=compare(run['prose']['rows'])), indent=2))


if __name__ == '__main__':
    main(Path(sys.argv[1]))

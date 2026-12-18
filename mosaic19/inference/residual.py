"""Diagnostic paired NMSE replay. Do not use for choosing K."""
import csv
import json
from pathlib import Path
import random
import sys


def summarize(report):
    assert report['fields']==['routed','layer_update_bf16','layer_output']
    models = {}
    for row in report['rows']:
        key = (row['source'],row['doc'])
        records = models.setdefault(row['model'],{})
        assert key not in records
        records[key] = row
    ref = models['teacher']
    for rows in models.values():
        assert rows.keys()==ref.keys()
        for key,r in rows.items():
            assert all(r[f]==ref[key][f] for f in ('token_sha','n','norm2'))
    assert all(not any(r['err2']) for r in models['repeat'].values())
    tech = sorted(k for k in ref if k[0]=='data')
    prose = sorted(k for k in ref if k[0]=='prose/data')
    assert (len(tech),len(prose))==(17,4)
    for label,keys in [('pilot',tech[:4]),('tech_remainder',tech[4:]),('tech_all',tech),('prose',prose)]:
        rng = random.Random(1919)
        draws = [[rng.choice(keys) for _ in keys] for _ in range(5000)]
        for i in (0,2):
            den = {k:ref[k]['norm2'][i] for k in keys}
            def nmse(name):
                return sum(models[name][k]['err2'][i] for k in keys)/sum(den.values())
            diff = {k:models['k176'][k]['err2'][i]-models['k192'][k]['err2'][i] for k in keys}
            def delta(sample):
                return sum(diff[k] for k in sample)/sum(den[k] for k in sample)
            samples = sorted(map(delta,draws))
            yield dict(corpus=label,docs=len(keys),field=report['fields'][i],
                       k176=nmse('k176'),k192=nmse('k192'),delta=delta(keys),
                       ci_low=samples[125],ci_high=samples[4874],
                       docs_better_176=sum(v<0 for v in diff.values()),
                       k176_cap8=nmse('k176_cap8'),k192_cap8=nmse('k192_cap8'),
                       q2=nmse('q2_upgrade0'),mixed138=nmse('q2_upgrade138'))


if __name__=='__main__':
    rows = list(summarize(json.loads(Path(sys.argv[1]).read_bytes())))
    out = csv.DictWriter(sys.stdout,rows[0].keys(),lineterminator='\n')
    out.writeheader()
    out.writerows(rows)

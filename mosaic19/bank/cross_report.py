"""Compare replacing noncenters to zeroing only their slots."""
import csv
import json
import sys
from itertools import product
from pathlib import Path

from .omitted_report import load


def compare(root):
    teacher = load(root,'K176_S2_R0_all_q4x131')
    bank = json.loads((root/'cross176.json').read_bytes())
    assert len(bank)==40
    docs = sorted(teacher[0]['docs'])
    for a,b in zip(teacher,bank):
        assert all(a[k]==b[k] for k in ('layer','bank','dev'))
        assert sorted(b['docs'])==docs
        for d,v in b['docs'].items():
            t = a['docs'][d]
            assert abs(v['power']-t['energy']) < 1e-10*v['power']
            assert abs(v['omitted']-t['excluded_energy']) < 1e-10*v['power']
            assert abs(v['full']-v['drop']-v['isolated']+v['omitted']-v['cross']) < 1e-10*v['power']

    def stats(rows,sample):
        values = [r['docs'][d] for r in rows for d in sample]
        s = {k:sum(v[k] for v in values) for k in values[0]}
        out = {k:v/s['power'] for k,v in s.items() if k!='power'}
        out['direct'] = out['isolated']-out['omitted']
        out['delta'] = out['full']-out['drop']
        return out

    for layer,rows in [(r['layer'],[r]) for r in bank]+[('pooled',bank)]:
        draws = sorted(stats(rows,s)['delta'] for s in product(docs,repeat=4))
        yield dict(layer=layer,**stats(rows,docs),lo=draws[6],hi=draws[249])


if __name__=='__main__':
    rows = list(compare(Path(sys.argv[1])))
    writer = csv.DictWriter(sys.stdout,fieldnames=list(rows[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)

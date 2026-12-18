"""Aggregate raw FP64 teacher contributions without treating cross terms as zero."""
import csv
import json
import sys
from itertools import product
from pathlib import Path


def load(root,suffix):
    rows=json.loads((root/f'omitted_{suffix}.json').read_text(encoding='utf8'))
    assert [r['layer'] for r in rows]==list(range(40))
    for row in rows:
        log=json.loads((root/f"bank_L{row['layer']:02}_{suffix}.json").read_text(encoding='utf8'))
        assert row['dev']==log['inputs']['dev']['sha256'] and row['bank']==log['sha256']
        assert sorted(row['docs'])==log['inputs']['dev']['docs']
        for v in row['docs'].values():
            assert abs(v['energy']-v['retained_energy']-2*v['projection']+v['excluded_energy'])<1e-9*v['energy']
    return rows


def summarize(rows,docs):
    values=[r['docs'][d] for r in rows for d in docs]
    sums={k:sum(v[k] for v in values) for k in values[0]}
    return dict(slots=sums['slots'],excluded=sums['excluded'],
                rate=sums['excluded']/sums['slots'],layer_tokens=sums['tokens'],
                affected=sums['affected'],affected_rate=sums['affected']/sums['tokens'],
                mass=sums['excluded_mass']/sums['mass'],
                slot_energy=sums['excluded_slot_energy']/sums['slot_energy'],
                sum_energy=sums['excluded_energy']/sums['energy'],
                projection=sums['projection']/sums['energy'],
                energy_difference=1-sums['retained_energy']/sums['energy'])


if __name__=='__main__':
    rows=load(Path(sys.argv[1]),sys.argv[2] if len(sys.argv)>2 else 'K176_S2_R0_all_q4x131')
    docs=sorted(rows[0]['docs'])
    assert len(docs)==4
    draws=[summarize(rows,ids) for ids in product(docs,repeat=4)]
    total=summarize(rows,docs)
    out=csv.DictWriter(sys.stdout,fieldnames=['layer',*total],lineterminator='\n')
    out.writeheader()
    for r in rows:
        out.writerow(dict(layer=r['layer'],**summarize([r],docs)))
    out.writerow(dict(layer='pooled',**total))
    for tag,index in [('lo',6),('hi',249)]:
        out.writerow(dict(layer=tag,**{k:sorted(x[k] for x in draws)[index] for k in total}))

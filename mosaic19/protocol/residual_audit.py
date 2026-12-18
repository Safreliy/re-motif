"""Sensitivity of the L00 bank ranking to omission of each dev document."""
import csv
import json
import random
import sys
from pathlib import Path


def verify(root,paired=None):
    report = json.loads((root/'ops_residual.json').read_bytes())
    if report['fields']!=['routed','layer_update_bf16','layer_output']:
        raise ValueError('unknown fields')
    rows = report['rows']
    by_id = {}
    for row in rows:
        models = by_id.setdefault(row['doc'],{})
        if row['model'] in models:
            raise ValueError('duplicate')
        models[row['model']] = row
    sequences = json.loads(Path(__file__).with_name('ops_sequences.json').read_bytes())
    check = {r['doc']:r for r in sequences}
    if len(check)!=len(sequences) or set(check)!=set(by_id):
        raise ValueError('sequence IDs')
    for r in rows:
        seq = check[r['doc']]
        if seq['token_sha_i64']!=r['token_sha'] or seq['n']!=r['n'] or seq['source']!=r['source']:
            raise ValueError('mismatched 64-bit tokens')
    audit = json.loads((root/'audit_L00.json').read_bytes())
    dev, = [s for s in audit['splits'] if s['split']=='dev']
    if [check[int(i)]['token_sha_i32'] for i in dev['docs']]!=dev['sequence_sha']:
        raise ValueError('mismatched 32-bit tokens')
    result = {}
    for label,ids in [('pilot',range(300000,300004)),('extra',range(300004,300017)),
                      ('technical',range(300000,300017)),('prose',range(350000,350004))]:
        for i in ids:
            item = by_id[i]
            if len({(r['token_sha'],r['n'],tuple(r['norm2'])) for r in item.values()})!=1:
                raise ValueError('unpaired documents')
            if any(item['repeat']['err2']):
                raise ValueError('identity')
        rng = random.Random(1919)
        draws = [rng.choices(ids,k=len(ids)) for _ in range(5000)] if paired is not None else []
        for index in (0,2):
            def nmse(key,sample):
                r = [by_id[i][key] for i in sample]
                return sum(d['err2'][index] for d in r)/sum(d['norm2'][index] for d in r)
            def diff(sample):
                return nmse('k176',sample)-nmse('k192',sample)
            a,b = nmse('k176',ids),nmse('k192',ids)
            delta = {i:diff([j for j in ids if j!=i]) for i in ids}
            wins = sum(by_id[i]['k176']['err2'][index]<by_id[i]['k192']['err2'][index] for i in ids)
            if paired is not None:
                dist = sorted(map(diff,draws))
                paired.append(dict(dataset=label,docs=len(ids),tokens=sum(check[i]['n'] for i in ids),
                    field=report['fields'][index],k176=a,k192=b,delta=a-b,wins176=wins,
                    ci95_lo=dist[125],ci95_hi=dist[4874],
                    omit_min=min(delta.values()),omit_max=max(delta.values())))
            if index==2:
                result[label] = dict(k176=a,k192=b,delta=a-b,wins176=wins,
                    n=len(ids),omission_delta_range=[min(delta.values()),max(delta.values())],
                    reversals=[i for i,d in delta.items() if d*(a-b)<0])
    return result


if __name__=='__main__':
    if '--csv' in sys.argv[2:]:
        paired = []
        verify(Path(sys.argv[1]),paired)
        writer = csv.DictWriter(sys.stdout,list(paired[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(paired)
    else:
        print(json.dumps(verify(Path(sys.argv[1])),indent=2))

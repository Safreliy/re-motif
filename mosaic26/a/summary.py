"""Aggregate development curves while preserving all paired runs."""
from pathlib import Path
import hashlib
import json
from statistics import mean, stdev
import sys


def collect(folder):
    rows = []
    summary = {}
    for mode in ('adaptive','static','random','planned','shared','replay','v1'):
        paired = []
        for seed in (26,27,28):
            path = folder / f'{seed}-{mode}.json'
            row = json.loads(path.read_text())
            with path.with_suffix('.pt').open('rb') as f:
                assert hashlib.file_digest(f,'sha256').hexdigest()==row['sha']
            assert row['seed']==seed and row['mode']==mode
            assert all(len(mask)==(0 if mode=='shared' else 12) for mask in row['masks'])
            assert [r['step'] for r in row['curve']]==[32,64,96,128,160,192]
            rows.append(row)
            paired.append(row)
        means = [mean(v['nll']) for row in paired for v in row['curve'][-1:]]
        summary[mode] = dict(curve=[mean(mean(row['curve'][i]['nll']) for row in paired)
                                    for i in range(6)],final=means,sd=stdev(means),
                             disabled_delta=[mean(row['disabled'])-mu for row,mu in zip(paired,means)],
                             seconds=sum(row['seconds'] for row in paired))
    assert len({r['params'] for r in rows})==1
    for a,b in [('adaptive','replay'),('random','static')]:
        for seed in (26,27,28):
            masks = [r['masks'] for r in rows if r['mode'] in (a,b) and r['seed']==seed]
            assert masks[0]==masks[1]
    return dict(inputs=json.loads((folder/'inputs.json').read_text()),summary=summary,runs=rows)


if __name__ == '__main__':
    data = collect(Path(sys.argv[1]))
    Path(sys.argv[2]).write_text(json.dumps(data,separators=(',',':'),allow_nan=False)+'\n')
    print(data['runs'][0]['params'])
    for name,row in data['summary'].items():
        print(name,*['%.7f'%x for x in (row['curve'][1],row['curve'][-1],row['sd'],*row['final'],
                                       *row['disabled_delta'],row['seconds'])])

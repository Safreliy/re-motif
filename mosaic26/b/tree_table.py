"""Verify every small CPU checkpoint hash and emit a compact paired ledger."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean


def collect(directory):
    runs=[]
    for seed in (26,27,28):
        for depth in (1,2,4):
            for link in ('sum','residual','gated'):
                base=directory/f'{seed}-{depth}-{link}'
                r=json.loads(base.with_suffix('.json').read_text())
                assert r['sha256']==sha256(base.with_suffix('.pt').read_bytes()).hexdigest()
                assert r['seed']==seed and r['config']==dict(kind='full',d=64,layers=2,
                       length=64,depth=depth,link=link,transfer='shared_aligned',halves=True)
                assert [v['step'] for v in r['curve']]==list(range(32,193,32))
                assert all(len(v['nll'])==2 for v in r['curve'])
                runs.append(r)
    assert len({r['params'] for r in runs})==1
    return runs


def summary(runs):
    entries={}
    for r in runs:
        k=(r['config']['depth'],r['config']['link'])
        entries.setdefault(k,{})
        assert r['seed'] not in entries[k]
        entries[k][r['seed']]=r
    for (depth,link),group in sorted(entries.items()):
        assert sorted(group)==[26,27,28]
        values=[mean(group[s]['curve'][-1]['nll']) for s in sorted(group)]
        yield dict(depth=depth,link=link,values=values,avg=mean(values),
                   disable=mean(mean(r['disabled']) for r in group.values())-mean(values),
                   seconds=sum(r['seconds'] for r in group.values()))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('directory',type=Path)
    p.add_argument('outfile',type=Path)
    a=p.parse_args()
    runs=collect(a.directory)
    for row in summary(runs):
        print(json.dumps(row))
    a.outfile.write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in runs))

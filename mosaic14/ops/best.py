"""Lock one dev-selected checkpoint per main family for a fresh CUDA restore."""
import argparse
import json
import math

from campaign import ALL, RAW, SEEDS
from extend import ROOT, add, save


def endpoint(name):
    assert (RAW / (name+'.rc')).read_text().strip()=='0'
    events=list(map(json.loads,(RAW/name/'metrics.jsonl').read_text().splitlines()))
    assert events[-1]['event']=='end'
    d=[e for e in events if e['event']=='dev'][-1]
    assert d['step']==4096 and len(d['docs'])==60
    nll=math.fsum(x['nll_sum'] for x in d['docs'])/sum(x['n_tokens'] for x in d['docs'])
    assert math.isclose(math.exp(nll),d['ppl'],rel_tol=1e-7)
    return {'run':name,'dev_nll':nll,'dev_ppl':math.exp(nll)}


def lock():
    best=[min((endpoint(f'{a}_{s}') for s in SEEDS),key=lambda x:x['dev_nll']) for a in ALL]
    path=ROOT/'best.json'
    encoded=json.dumps(best,indent=2,allow_nan=False)+'\n'
    if path.exists() and path.read_text()!=encoded:
        raise ValueError('Dev selection changed')
    path.write_text(encoded)
    return [r['run'] for r in best]


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['lock','append','audit'])
    mode=p.parse_args().mode
    runs=lock()
    print(*runs)
    if mode=='append':
        add('restore_best',['ops/verify_saved.py',*[r for r in runs if not r.endswith('_101')]])
        save()
    if mode=='audit':
        for r in runs:
            v=json.loads((RAW/r/'restored.json').read_text())
            assert v['exact'] and v['max_doc_delta_nll']==0, r
            print(r,v['bytes'],v['checkpoint_sha256'])

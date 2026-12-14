"""Audit the validation-only controls and report paired 2x2 contrasts."""
import argparse
from collections import defaultdict
from itertools import product
import json
from pathlib import Path

import data
import graph_factor
import stats


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def key(r):
    return r['task'],r['seed'],r['support']


def hits(r):
    assert r['split']=='validation' and r['task'] in ('c10','c11') and r['k']==100
    assert r['n']==len(r['pred'])==1250 and set(r['pred'])<=set(range(5))
    correct = sum(y==i//250 for i,y in enumerate(r['pred']))
    assert correct==r['correct']
    v = r['log']['correct']
    assert len(v)==32 and v.index(max(v))==r['log']['winner']
    return 100*correct/1250


def describe(points):
    d = stats.describe(points)
    return dict(mean=d['mean'],lo=d['lo'],hi=d['hi'],n=len(points),
                by_task={t:sum(v for c,v in points.items() if c[0]==t)/15 for t in ('c10','c11')})


def summarize(rows,logs,mode,prefix):
    source = read(logs/(prefix+'01.jsonl'))
    original = {(key(r),r['method']):r for r in read(logs/(prefix+'02.jsonl'))}
    assert len(original)==60
    source = {(r['seed'],r['config']['grow']):r for r in source}
    assert len(source)==10
    expected = set(product(('c10','c11'),range(5),range(3)))
    cells,ids = defaultdict(dict),{}
    replay,unmatched,winner_changes = 0,0,0
    for r in rows:
        if r['mode']!=mode:
            continue
        task,s,rep = key(r)
        case = r['case']
        assert key(r) in expected and key(r) not in cells[case]
        cells[case][key(r)] = hits(r)
        meta = r['log']['source']
        assert r['log']['adapt_seed']==data.adapt_seed(task,s,rep)
        assert meta['source_sha']==[source[s,grow]['sha256'] for grow in (False,True)]
        assert meta['replay_top']==meta['top'] and meta['different']==0
        assert meta['replay_max_error']<1e-7 and meta['replay_score_error']<1e-7
        assert meta['grown_sha']!=meta['static_sha']
        old = ids.setdefault(s,meta)
        assert meta==old
        table = 'pre' if case in ('top4','random4') else ('grown' if case.endswith('_grow') else 'static')
        assert r['log']['table_sha']==meta[table+'_sha']
        if case in ('static_static','grow_grow'):
            base = original[key(r),'free_'+case.split('_')[0]]
            replay += 1
            unmatched += sum(x!=y for x,y in zip(base['pred'],r['pred']))
            winner_changes += int(base['log']['winner']!=r['log']['winner'])
    assert all(set(cases)==expected for cases in cells.values()) and len(cells)==6
    for seed,meta in ids.items():
        h = source[seed,True]['log'][1]
        lib = [None]*68+[p['type'] for p in sorted((a for a in h['proposals'] if a['accepted']),
                                                    key=lambda a:a['id'])]
        _,info = graph_factor.quartets(seed,h,lib)
        for k,v in info.items():
            assert meta[k]==v
    # First label denotes which definitions are used, second denotes the table.
    # Interaction = [grow-grow - static-grow] - [grow-static - static-static].
    contrast = dict(
        top_minus_random={'top4':1,'random4':-1},
        native={'grow_grow':1,'static_static':-1},
        definitions_at_grown={'grow_grow':1,'static_grow':-1},
        definitions_at_static={'grow_static':1,'static_static':-1},
        table_at_grown={'grow_grow':1,'grow_static':-1},
        table_at_static={'static_grow':1,'static_static':-1},
        interaction={'grow_grow':1,'static_grow':-1,'grow_static':-1,'static_static':1})
    results = {}
    for name,coefs in contrast.items():
        values = {k:sum(cells[a][k]*coef for a,coef in coefs.items()) for k in expected}
        results[name] = describe(values)
    return dict(source=[ids[s] for s in range(5)],native_repeat=dict(
        repeated=replay,different_predictions=unmatched,different_winners=winner_changes),
        accuracy={k:describe(v) for k,v in cells.items()},delta_pp=results)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('logs',type=Path)
    p.add_argument('out',type=Path)
    args = p.parse_args()
    rows = read(args.logs/'z30.jsonl')
    assert len(rows)==360
    result = {mode:summarize(rows,args.logs,mode,prefix) for mode,prefix in [('spatial','f'),('dag','h')]}
    args.out.write_text(json.dumps(result,sort_keys=True,indent=2)+'\n')


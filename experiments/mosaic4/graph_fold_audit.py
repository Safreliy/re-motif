"""Check source-only blocks from saved files without opening any test labels."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from itertools import product
import json
from pathlib import Path

import torch
import data
import graph
import graph_audit
import graph_fold
import graph_lineage
import graph_modes
import library


def source_check(r,state,plan):
    block = plan['blocks'][r['block']]
    assert r['recipients']==block['recipients'] and r['donors']==block['donors']
    mode,grow = r['config']['mode'],r['config']['grow']
    assert r['config']==dict(grow=grow,mode=mode,steps=300,batch=64,population=16,pack=8)
    assert r['plan_sha']==graph_fold.EXPECTED
    assert r['data_sha']=={name:{k:plan['tasks'][name]['sha256'][k] for k in ('fit','hold')}
                           for name in block['donors']}
    assert graph_fold.table_sha(state['w'])==r['table_sha']
    graph.validate(state['lib'],state['w'])
    lib,_ = library.base(r['seed'])
    maps = [library.make_map(lib,1009*r['seed']+i,mode) for i in range(8)]
    for gen,h in enumerate(r['log'],1):
        assert h['generation']==gen and len(h['baseline'])==8
        assert all(len(v)==8 for v in h['baseline']) and len(h['proposals'])==16
        accepted = []
        top = sorted(range(8),key=lambda i:-h['baseline'][i][i])[:4]
        for p in h['proposals']:
            assert len(p['original'])==len(p['acc'])==8
            if not grow:
                assert 'type' not in p
                continue
            d = p['source_task']
            assert d in top and block['donors'][d]==p['donor']
            assert p['donor'] not in block['recipients']
            assert maps[d]['nodes'][p['source_pos']][0]==p['type']['nodes'][0][0]
            if p['accepted']:
                accepted.append(p)
        if grow:
            assert len(accepted)==h['survivors']
            accepted.sort(key=lambda p:p['id'])
            for a in accepted:
                assert len(lib)==a['id']
                lib.append(a['type'])
            maps = [graph_modes.make_map(lib,a['scaffold_seed'],mode,forced=a['id'],source=True)
                    for a in [accepted[i%len(accepted)] for i in range(8)]]
            for a,calls in zip(accepted,h['training_usage']):
                assert calls==[sum(k==a['id'] for k,_ in g['nodes']) for g in maps]
    assert state['lib']==lib


def audit(log,root,plan):
    source = {}
    seen = set()
    count = defaultdict(Counter)
    unique = defaultdict(set)
    for r in sorted(graph_lineage.read(log),key=lambda r:r['method']!='fold_source'):
        state = graph_lineage.load_checkpoint(root,r)
        if r['method']=='fold_source':
            source_check(r,state,plan)
            assert r['checkpoint'] not in source
            source[r['checkpoint']] = r,state
            continue
        src,bank = source[r['source']]
        mode,k = r['mode'],r['k']
        block,seed,t,rep = r['block'],r['seed'],r['task'],r['support']
        grow = src['config']['grow']
        key = block,seed,t,rep,k,grow
        assert key not in seen
        seen.add(key)
        assert src['block']==block and src['seed']==seed and src['config']['mode']==mode
        assert r['method']==('fold_grow' if grow else 'fold_static')
        assert t in src['recipients'] and t not in src['donors']
        assert src['sha256']==r['source_sha'] and src['table_sha']==r['table_sha']
        assert bank['lib']==state['lib'] and torch.equal(bank['w'],state['w'])
        assert r['plan_sha']==graph_fold.EXPECTED and r['split']=='source_fold'
        meta = plan['tasks'][t]['sha256']
        assert r['query_sha']==meta['query'] and r['support_sha']==meta['support'][str(k)][str(rep)]
        assert len(r['pred'])==r['n']==1200 and set(r['pred'])<=set(range(5))
        assert sum(i//240==y for i,y in enumerate(r['pred']))==r['correct']
        start = data.adapt_seed(t,seed,rep)
        scores = r['log']['correct']
        winner = r['log']['winner']
        assert start==r['adapt_seed'] and len(scores)==32 and winner==scores.index(max(scores))
        g = library.make_map(bank['lib'],1009*start+winner,mode)
        assert state['map']==g and state['head'].shape==(193,5) and torch.isfinite(state['head']).all()
        d,_,where = graph_audit.details(bank['lib'],g)
        if mode=='dag':
            assert d['calls']<=48 and d['depth']<=12 and d['mac_patch']<=1024
        group = f"{mode}/{block}/{k}/{r['method']}"
        count[group].update(maps=1,placements=d['macro_calls'],
                            with_multilevel=int(d['multilevel_ids']>0),mac_patch=d['mac_patch'])
        unique[group].update((seed,idx) for idx in where)
    expected = {(b,s,t,rep,k,grow) for b in range(5)
                for s,t,rep,k,grow in product(range(5),plan['blocks'][b]['recipients'],range(3),
                                               [100,20],[True,False])}
    assert len(source)==50 and seen==expected
    return dict(checked_source=len(source),checked_transfer=len(seen),by_block={
        key:dict(values,distinct_types=len(unique[key])) for key,values in count.items()})


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('log',type=Path)
    p.add_argument('root',type=Path,help='Parent directory of unpacked checkpoint directories')
    p.add_argument('out',type=Path)
    p.add_argument('--docs',type=Path,default=Path('docs/mosaic4'))
    args = p.parse_args()
    manifest = json.loads((args.docs/'manifest.json').read_text())['tasks']
    plan = graph_fold.read_plan(manifest,args.docs/'source_fold.json')
    result = audit(args.log,args.root,plan)
    args.out.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')


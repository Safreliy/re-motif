"""Rebuild the validation ranking from raw GPU rows. No test input."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

if __package__:
    from . import recount, stats
else:
    import recount, stats

BASE = dict(W=64,L=8,K=16,M=32,gain=1.3,route_bias=0.,diversity=0.,
            tau=.25,steps=200,lr=.02,addr_lr=.1,route_lr=.1)
CHANGES = [
    dict(L=1),dict(L=2),dict(L=4),{},dict(W=128,L=4),dict(W=256,L=4),
    dict(K=8,M=16),dict(K=32,M=64),dict(M=8),dict(M=128),dict(gain=.8),
    dict(route_bias=.15),dict(diversity=.05),dict(tau=.1),dict(tau=.5),
    dict(steps=50),dict(steps=400),dict(steps=10),dict(steps=20),dict(steps=100),
    dict(lr=.005),dict(addr_lr=.03),dict(route_lr=.03),
    dict(lr=.005,addr_lr=.03,route_lr=.03)]
ORDER = [3,2,1]+list(range(4,25))


def bits(method,cfg,n=16):
    """Independent accounting for the four configurations with a trained head."""
    def byte_pad(x):
        return 8*((x+7)//8)
    k,m = cfg['K'],cfg['M']
    kb = (k-1).bit_length()
    shared = 256+64*k
    if method[0]=='h':
        shared += m*4*kb
        addr = (m-1).bit_length()
    else:
        addr = kb*4
    cell_bits = addr+(2 if method[1]=='l' else 0)
    private = cfg['W']*cfg['L']*cell_bits+5*8+32*(cfg['W']+1)*5
    return byte_pad(shared)+n*byte_pad(private)


def check_config(r,i):
    cfg = r['config']
    expected = BASE | CHANGES[i-1]
    if cfg.get('pretrain'):
        expected['steps'] = 1000
        assert cfg['tasks']==list(range(12))
    else:
        assert cfg['tasks']==list(range(12,16))
        assert r['shot']==20 and r['n']==500 and cfg['source'].startswith(r['id'][:3]+'_')
    for key,val in expected.items():
        if cfg.get(key,BASE[key])!=val:
            raise ValueError((r['id'], key, cfg.get(key),val))
    assert r['dataset']=='cifar' and r['phase']!='test'
    assert cfg['train_head'] and cfg['batch']==128
    assert r['method'] in stats.METHODS


def rank(folder,queuenames):
    groups = defaultdict(list)
    seen = {}
    docs = Path(__file__).resolve().parents[2]/'docs'/'mosaic3'
    old,new = [json.loads((docs/n).read_text()) for n in ('splits.json','splits-v2.json')]
    original = {}
    for name in ['val1',*queuenames]:
        rows = list(recount.read_jobs(folder/name))
        recount.verify_counts(rows)
        recount.verify_splits(rows,old if name=='val1' else new)
        for r in rows:
            i = ORDER[int(r['id'][1:3])]
            check_config(r,i)
            if r['config'].get('pretrain'):
                seen[r['config']['id']] = (i,r['seed'],r['method'])
            elif name=='val1':
                original[r['id']] = r
            else:
                groups[i].append(r)
    table = []
    paired = 0
    for i,group in sorted(groups.items()):
        for r in group:
            assert seen[r['config']['source']]==(i,r['seed'],r['method'])
            if i<=6:
                orig = original[r['id']]
                if orig['support']['ids_hash']==r['support']['ids_hash']:
                    assert orig['pred_hash']==r['pred_hash']
                    paired += 1
        a = stats.compare(group)
        assert a['levels']==dict(task=[12,13,14,15],seed=[100,101,102],rep=[0,1,2])
        cfg = BASE | CHANGES[i-1]
        correct,n = sum(r['correct'] for r in group),sum(r['n'] for r in group)
        table.append(dict(candidate=i,job=group[0]['id'][:3],settings=cfg,correct=correct,n=n,
                          mean=100*correct/n,bits16_sum=sum(bits(m,cfg) for m in stats.METHODS),
                          methods={m:a['accuracy'][m]['mean'] for m in stats.METHODS}))
    check = recount.check
    count = {'recheck':6,'val2':17,'val3':24}[queuenames[-1]]
    check(paired==792 and sorted(groups)==list(range(1,count+1)),'incomplete validation')
    def winner(z):
        return min(z,key=lambda r:(-r['correct'],r['bits16_sum'],r['candidate']))['candidate']
    check(winner(table[:6])==4,'unexpected first stage')
    return dict(unchanged_hashes=paired,primary=winner(table[:17]) if count>=17 else None,
                exploratory=winner(table[17:]) if count==24 else None,table=table)


def control_rank(folder):
    """Best learning rates and random-bank gain by unrounded count."""
    rows = list(recount.read_jobs(folder))
    recount.verify_counts(rows)
    docs = Path(__file__).resolve().parents[2]/'docs'/'mosaic3'
    recount.verify_splits(rows,json.loads((docs/'splits-v2.json').read_text()))
    groups = defaultdict(lambda:defaultdict(list))
    allowed = ('head','mlp','cnn','free','scratch','random_bank')
    for r in rows:
        m = r['method']
        key = 'scale' if m=='random_bank' else 'lr'
        cfg = r['config']
        assert m in allowed and r['phase']=='val' and r['dataset']=='cifar'
        assert r['shot']==20 and r['n']==500
        assert m!='scratch' or len(cfg['tasks'])==1
        groups[m][cfg[key]].append(r)
    result = {}
    for m in allowed:
        rates = (.5,.75,1.,1.5) if m=='random_bank' else (.001,.003,.01,.03)
        assert set(groups[m])==set(rates)
        scores = {}
        for v in rates:
            subset = groups[m][v]
            levels,x = stats.cube(subset,[m])
            assert levels==dict(task=[12,13,14,15],seed=[100,101,102],rep=[0,1,2])
            scores[v] = sum(r['correct'] for r in subset)
        result[m] = dict(chosen=min(rates,key=lambda v:(-scores[v],v)),
                         n=18000,correct=scores)
    return result


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--controls',action='store_true')
    p.add_argument('--through',choices=['recheck','val2','val3'],default='val3')
    a = p.parse_args()
    names = ['recheck','val2','val3']
    out = rank(a.root,names[:names.index(a.through)+1])
    if a.controls:
        out['controls'] = control_rank(a.root/'tune')
    print(json.dumps(out,indent=2,sort_keys=True))

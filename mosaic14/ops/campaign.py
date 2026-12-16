"""Construct confirmatory jobs using checked paired tuning endpoints only."""
import argparse
import json
from pathlib import Path
import sys

from extend import ROOT, DATA, train, save, add

sys.path.insert(0,str(ROOT.parents[1]))
from lr_check import select

RAW = ROOT.parents[1]/'raw'
BASE = ('hier_both','flat_both','narrow','wide','tied','two_stage')
CANDIDATES = ('a_layer_norm','b_mixed','c_slow','c_fixed')
D = ('evo_loss','evo_gradient','evo_random','evo_unchanged')
ALL = BASE+CANDIDATES+D
SEEDS = (101,113,127,139,151,163)


def order(names, i):
    shift = (3*(i//2)+i//4)%len(names)
    group = names[shift:]+names[:shift]
    return group[::-1] if i%2 else group


def choose(names, label):
    results={name:select(RAW,name) for name in names}
    path=ROOT/(label+'.json')
    data=json.dumps(results,indent=2,allow_nan=False)+'\n'
    if path.exists() and path.read_text()!=data:
        raise ValueError('selection changed: '+label)
    path.write_text(data)
    for name,r in results.items():
        print(name,r['lr'],[round(x['ppl'],4) for x in r['cells']])
    return results


def build(phase):
    if phase=='base':
        results=choose(BASE,'selection_base')
        for name in BASE:
            train(name+'_101',dict(results[name]['config'],seed=101,lr=results[name]['lr'],save=True))
        return
    results=choose(ALL,'selection')
    def score(name):
        r=results[name]
        metrics=RAW/r['cells'][0]['run']/'metrics.jsonl'
        with metrics.open() as f:
            params=json.loads(next(f))['params']
        return r['mean_dev_nll'][r['lr']], params, name
    winner=min(CANDIDATES,key=score)
    print('winner',winner)
    large=tuple('large_'+name for name in BASE+(winner,) if name!='tied')
    if phase=='scale_lr':
        for i,lr in enumerate((.0015,.003)):
            for name in order(large,i):
                src=name.removeprefix('large_')
                cfg=results[src]['config']
                model=dict(cfg['model'],d=384,seq=512,heads=6,hidden=384 if src=='narrow' else 1152)
                train(f'{name}_197_{lr}',dict(cfg,model=model,batch=16,seed=197,lr=lr,save=False))
        return
    names=ALL if phase=='main' else BASE+(winner,)
    seeds=SEEDS
    if phase=='scale':
        names=large
        seeds=SEEDS[:2]
        results=choose(names,'selection_large')
    for i,seed in enumerate(seeds):
        group=order(names,i)
        if phase=='wall' and winner=='c_slow':
            j=group.index('c_slow')+(i%2==0)
            group=group[:j]+('c_fixed',)+group[j:]
        for name in group:
            cfg=dict(results[name]['config'],seed=seed,lr=results[name]['lr'],save=True)
            if phase=='wall':
                cfg.update(wall_s=48,warmup=204)
            prefix='wall_' if phase=='wall' else ''
            if phase=='wall' and name=='c_fixed' and winner=='c_slow':
                prefix='extra_wall_'
                cfg['save']=False
            train(f'{prefix}{name}_{seed}',cfg)
            if phase=='main' and name=='b_mixed' and seed==101:
                add('b_probe_101',['src/b_probe.py','--ckpt','raw/b_mixed_101/last.pt',
                    '--data',DATA,'--out','raw/b_probe_101.json','--docs','0'])
        if phase=='main' and seed==101:
            add('restore_first',['ops/verify_saved.py',*[n+'_101' for n in ALL]])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('phase',choices=['base','main','wall','scale_lr','scale'])
    phase=parser.parse_args().phase
    build(phase)
    if phase=='scale':
        local=json.loads((ROOT/'selection_large.json').read_text())
        remote=json.loads((RAW/'scale_selection_gpu.json').read_text())
        if local!=remote:
            raise ValueError('GPU and independently computed selection disagree')
        add('release_benchmarks',['ops/priority.py','release'])
    save()

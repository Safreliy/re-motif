"""Precommit dev-only follow-ups after six complete paired main seeds."""
import argparse
from hashlib import sha256
import json
import math
import sys

from campaign import RAW, ALL, SEEDS, select
from extend import ROOT, DATA, load, add, train, save

sys.path.insert(0,str(ROOT.parents[1]))
from c_reserve import configs

POOL=('b_mixed','evo_loss','evo_gradient','evo_random')
OUT=ROOT/'reserve.json'


def lock(path,obj):
    text=json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n'
    if path.exists() and path.read_text()!=text:
        raise ValueError('observations changed: '+str(path))
    path.write_text(text)


def choose():
    for n in ALL:
        for seed in SEEDS:
            if (RAW/f'{n}_{seed}.rc').read_text()!='0':
                raise ValueError((n,seed))
    scores={}
    for n in POOL:
        entries=[]
        for seed in SEEDS:
            run=f'{n}_{seed}'
            raw=(RAW/run/'metrics.jsonl').read_bytes()
            rows=[json.loads(row) for row in raw.splitlines()]
            dev=[r for r in rows if r['event']=='dev'][-1]
            if not (rows[0]['config']==load(run) and rows[-1]['event']=='end'
                    and dev['step']==4096 and dev['n_tokens']==321863 and len(dev['docs'])==60):
                raise ValueError(run)
            entries.append(dict(run=run,metrics_sha256=sha256(raw).hexdigest(),
                                nll=math.fsum(r['nll_sum'] for r in dev['docs'])/dev['n_tokens']))
        scores[n]=dict(entries=entries,nll=math.fsum(x['nll'] for x in entries)/len(entries))
    winner=min(POOL,key=lambda n:(scores[n]['nll'],n))
    return scores,winner


def prepare():
    scores,winner=choose()
    base=load(winner+'_197_0.0015')
    base['model']['stage_norm']='layer'
    base['save']=False
    plan={'sources':scores,'winner':winner,'compare_to':['hier_both','a_layer_norm',winner],
          'timing':dict(utc='2026-12-16T14:50:00Z',minimum_per_run_s=65,minimum_triplet_s=195),
          'grid':{},'groups':[],'aligned':{}}
    for lr in [.0015,.003]:
        plan['grid'][f'extra_combo_197_{lr}']=dict(base,lr=lr)
    for i,seed in enumerate(SEEDS):
        pair=list(configs(seed))
        order=pair[::-1] if i%2 else pair
        group=[(f'extra_combo_{seed}',dict(base,seed=seed,lr='grid_minimum'))]+order
        plan['groups'].append(group)
        aligned=load(f'b_mixed_{seed}')
        aligned['model']['options']['align_channels']=True
        plan['aligned'][f'extra_b_aligned_{seed}']=dict(aligned,lr=.0015,save=False)
    lock(OUT,plan)
    print(winner,sha256(OUT.read_bytes()).hexdigest())


def schedule(plan,lr,budget):
    jobs=[]
    for group in plan['groups']:
        if budget<65:
            return jobs
        for name,cfg in (group if budget>=195 else group[:1]):
            if cfg['lr']=='grid_minimum':
                cfg=dict(cfg,lr=lr)
            jobs.append((name,cfg))
            budget-=65
    for seed in SEEDS:
        if budget<65: break
        name=f'extra_b_aligned_{seed}'
        jobs.append((name,plan['aligned'][name]))
        budget-=65
    return jobs


def publish(args):
    import time
    from datetime import datetime
    plan=json.loads(OUT.read_text())
    deadline=datetime.fromisoformat(plan['timing']['utc']).timestamp()
    budget=int(deadline-time.time()-args.delay)
    if args.action=='grid':
        if budget<130:
            raise ValueError('insufficient reserve for both rates')
        batch=list(plan['grid'].items())
    else:
        chosen=select(RAW,'extra_combo')
        lock(ROOT/'selection_extra.json',chosen)
        batch=schedule(plan,chosen['lr'],budget)
    if not batch:
        raise ValueError('no time left')
    for name,cfg in batch:
        if name.startswith('extra_c_'):
            rel='cfg/'+name+'.json'
            lock(ROOT/rel,cfg)
            add(name,['src/c_reserve.py','--config',rel,'--data',DATA,'--out','raw/'+name])
        else:
            train(name,cfg)
    print('reserve',budget,'s',len(batch),'jobs')
    lock(ROOT/('reserve_'+args.action+'.json'),dict(budget_s=budget,delay_s=args.delay,
         ids=[name for name,cfg in batch],utc_epoch=time.time()))
    save()


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['prepare','grid','followup'])
    parser.add_argument('--delay',type=float,default=12,help='allow for upload and earlier jobs in seconds')
    args=parser.parse_args()
    if args.action=='prepare':
        prepare()
    else:
        publish(args)

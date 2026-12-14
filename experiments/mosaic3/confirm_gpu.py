"""Produce balanced GPU queues from validation results. Run before test release."""
from collections import defaultdict
import gzip
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]/'docs'/'mosaic3'/'operator'
MAIN = ('ff','fl','hf','hl')
TUNED = ('head','mlp','cnn','free','scratch','random_bank')
FIXED = ('random_graph','rms','random_defs','rms_defs','cycled','frozen_map')
RATES = (.001,.003,.01,.03)
SCALES = (.5,.75,1.,1.5)
BUDGETS = {
    'equal1': ((8,49,32),(8,33,32),(8,18,483),(8,17,435)),
    'equal16': ((9,16,32),(8,16,32),(15,19,451),(14,19,195)),
}


def selected(name='primary'):
    return json.loads((ROOT/(name+'.json')).read_bytes())[0]['config']


def independent(job):
    """A scratch library may only see its own task's labels."""
    if job['method']!='scratch' or job['dataset']!='cifar':
        yield job
    else:
        for t in job.get('tasks',[12,13,14,15]):
            yield dict(job,tasks=[t],id=job['id']+'_t'+str(t))


def tune(cfg):
    for seed in range(100,103):
        for m in TUNED:
            scales = m=='random_bank'
            for j,value in enumerate(SCALES if scales else RATES):
                for rep in range(3):
                    job = dict(cfg,id=f'ctrl{j}_{m}_{seed}_{rep}',dataset='cifar',
                               phase='val',method=m,seed=seed,rep=rep,shot=20)
                    job['scale' if scales else 'lr'] = value
                    yield from independent(job)


def choose(path):
    counts = defaultdict(lambda: defaultdict(list))
    with gzip.open(path/'logs.jsonl.gz') as f:
        for line in f:
            r = json.loads(line)
            m = r['method']
            assert m in TUNED and r['phase']=='val' and r['n']==500
            counts[m][r['config']['scale' if m=='random_bank' else 'lr']].append(r['correct'])
    answer = {}
    for m in TUNED:
        table = counts[m]
        assert len(table)==4 and all(len(x)==36 for x in table.values())
        winner = min(table,key=lambda x:(-sum(table[x]),x))
        answer[m] = dict(params={'scale' if m=='random_bank' else 'lr':winner},
                         mean_pct={x:sum(v)/180 for x,v in table.items()})
    return answer


def pretrain(family,cfg,seed,m,domain='cifar',tasks=None):
    name = f'{family}_{domain}_{m}_{seed}'
    job = dict(cfg,method=m,dataset=domain,seed=seed,phase='source',shot=None,pretrain=True,
               id=name,steps=1000,tasks=tasks or (list(range(12)) if domain=='cifar' else [-1]))
    if family=="main" and seed==200 and m=="hl":
        job.update(export=True,examples=True)
    return job


def adapt(family,cfg,seed,m,source,shots,reps,*,phase='test',domain='cifar',tasks=None):
    if tasks is None:
        tasks = [-1] if domain!='cifar' else list(range(16,20) if phase=='test' else range(12,16))
    for shot in shots:
        for rep in range(reps):
            sample = seed in (100,200) and rep==0
            job = dict(cfg,id=f'{family}_{domain}_{m}_{seed}_{shot}_{rep}',family=family,
                       method=m,seed=seed,rep=rep,dataset=domain,tasks=tasks,phase=phase,
                       shot=shot,source=source,export=sample,examples=sample,bench=False)
            if family=='main':
                job.update(export=sample or shot==20,bench=sample and shot==20,quantize=True)
            yield job


def factorial(family,cfg,seed,shots,reps,*,src='cifar',dst='cifar',split=0,phase='test'):
    target = None
    train = None
    if split:
        target = list(range(4*(split-1),4*split))
        train = sorted((set(range(12))|set(range(16,20)))-set(target))
    for i,m in enumerate(MAIN):
        conf = dict(cfg)
        if family in BUDGETS:
            L,K,M = BUDGETS[family][i]
            conf.update(L=L,K=K,M=M)
        job = pretrain(family,conf,seed,m,src,train)
        yield job
        yield from adapt(family,conf,seed,m,job['id'],shots,reps,
                         domain=dst,tasks=target,phase=phase)


def extra(cfg,seed,params,*,phase='test',reps=5,shots=(20,),src='cifar',dst='cifar'):
    """Regenerate frozen libraries once for this self-contained queue."""
    for m in MAIN:
        source = pretrain('control',cfg,seed,m,src)
        yield source
        for job in adapt('discrete',cfg,seed,m,source['id'],shots,reps,domain=dst,phase=phase):
            yield dict(job,train_head=False)
    # The last library (hl) is common to all four. Flat maps ignore its definitions.
    for m in MAIN:
        yield from adapt('shared',cfg,seed,m,source['id'],shots,reps,domain=dst,phase=phase)
    for m in TUNED+FIXED:
        lib = source['id'] if m in FIXED else None
        conf = dict(cfg,**params.get(m,{}).get('params',{}))
        for job in adapt('control',conf,seed,m,lib,shots,reps,domain=dst,phase=phase):
            if m in TUNED and seed in (100,200) and job['rep']==0 and job['shot']==20:
                job['bench']=True
            yield from independent(job)


def produce(name,cfg):
    if name=='tune':
        yield from tune(cfg)
    elif name=='check_controls':
        params = json.loads((ROOT/'chosen_controls.json').read_bytes())
        for seed in range(100,103):
            yield from extra(cfg,seed,params,phase='val',reps=3)
    elif name=='scale':
        for seed in range(100,103):
            for w in (64,128,256):
                for l in (8,16):
                    yield from factorial(f'size{w}x{l}',dict(cfg,W=w,L=l),seed,(20,),3,phase='val')
    elif name=='main':
        for seed in range(200,220):
            yield from factorial(name,cfg,seed,(20,5,100),5)
    elif name in BUDGETS:
        for seed in range(200,210):
            yield from factorial(name,cfg,seed,(20,),5)
    elif name=='controls':
        params = json.loads((ROOT/'chosen_controls.json').read_bytes())
        for seed in range(200,220):
            yield from extra(cfg,seed,params)
    elif name=='common_init':
        for seed in range(200,205):
            for m in ('fl','hl'):
                source = pretrain(name,cfg,seed,m)
                yield source
                for job in adapt(name,cfg,seed,m,source['id'],(20,),3):
                    yield dict(job,common_init=True,export=True)
    elif name=='secondary':
        for seed in range(200,210):
            yield from factorial(name,selected('secondary'),seed,(20,),5)
    elif name=='wide':
        for seed in range(200,205):
            for w in (128,256):
                for l in (8,16):
                    yield from factorial(f'wide{w}x{l}',dict(cfg,W=w,L=l),seed,(20,),3)
    elif name=='capacity':
        for seed in range(200,210):
            for M in (32,128):
                for job in factorial(f'capacity{M}',dict(cfg,M=M),seed,(20,),5):
                    if job['method'] in ('hf','hl'):
                        yield job
    elif name=='more_controls':
        params = json.loads((ROOT/'chosen_controls.json').read_bytes())
        for seed in range(200,210):
            yield from extra(cfg,seed,params,shots=(5,100),reps=3)
    elif name=='splits':
        for seed in range(200,210):
            for n in (1,2,3):
                yield from factorial(f'split{n}',cfg,seed,(20,),5,split=n)
    elif name=='domain_controls':
        params = json.loads((ROOT/'chosen_controls.json').read_bytes())
        for seed in range(200,205):
            for src,dst in [('mnist','fashion'),('fashion','mnist')]:
                for job in extra(cfg,seed,params,shots=(50,10,200),reps=3,src=src,dst=dst):
                    if (job.get('pretrain') and job['method']=='hl') or job['method'] in TUNED+('random_graph','rms'):
                        yield job
    elif name=='domains':
        for seed in range(200,210):
            for src,dst in [('mnist','fashion'),('fashion','mnist')]:
                yield from factorial(name,cfg,seed,(50,10,200),3,src=src,dst=dst)
    else:
        raise ValueError(name)


if __name__=='__main__':
    name = sys.argv[1]
    if name=='choose':
        print(json.dumps(choose(ROOT/'tune'),indent=1))
    else:
        jobs = list(produce(name,selected()))
        assert len(set(j['id'] for j in jobs))==len(jobs)
        assert all(j.get('source') in {None}|{k['id'] for k in jobs if k.get('pretrain')} for j in jobs)
        Path(name+'.json').write_text(json.dumps(jobs,indent=1)+'\n')
        print(name,len(jobs),sum(j['steps'] for j in jobs))


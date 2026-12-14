"""Write reproducible queues."""
import json
from pathlib import Path
import sys


def pilot():
    for dataset,shot in [('mnist',50),('fashion',50),('cifar',20)]:
        for m in ['head','mlp','cnn']:
            yield dict(id=f'p0_{dataset}_{m}',method=m,shot=shot,dataset=dataset,bench=True,
                       lr=.003 if m=='cnn' else .02)


def transfer(prefix, src, dst, m, seed=100, reps=(0,), shots=None, **kw):
    key = f"{prefix}_{src}_{m}_{seed}"
    source_tasks = list(range(12)) if src=='cifar' else [-1]
    yield dict(id=key,method=m,dataset=src,shot=None,seed=seed,steps=1000,pretrain=True,
               tasks=source_tasks,**kw)
    for shot in shots or ([20] if dst=='cifar' else [50]):
        for rep in reps:
            yield dict(id=f"{key}_{dst}_{shot}_{rep}",method=m,dataset=dst,shot=shot,seed=seed,
                       rep=rep,source=key,export=True,bench=rep==0,**kw)


def pilot1():
    for src,dst in [('mnist','fashion'),('cifar','cifar'),('fashion','mnist')]:
        for m in ('ff','fl','hf','hl'):
            yield from transfer('p1',src,dst,m)


def val1():
    for seed in range(100,103):
        for i,(W,L) in enumerate([(64,4),(64,2),(64,1),(64,8),(128,4),(256,4)]):
            for m in ("ff","fl","hf","hl"):
                for job in transfer(f"v{i:02d}","cifar","cifar",m,seed,reps=range(3),
                                    W=W,L=L,phase="val"):
                    job.update(bench=False,export=False)
                    yield job


def recheck():
    # Reuse completed val1 source libraries; re-evaluate every support replicate.
    for job in val1():
        if not job.get('pretrain'):
            yield job


def val2(best,secondary=False):
    variants = [dict(K=8,M=16),dict(K=32,M=64),dict(K=16,M=8),dict(K=16,M=128),
                dict(gain=.8),dict(route_bias=.15),dict(diversity=.05),dict(tau=.1),
                dict(tau=.5),dict(steps=50),dict(steps=400)]
    if secondary:
        variants = [dict(steps=n) for n in (10,20,100)] + [
            dict(lr=.005),dict(addr_lr=.03),dict(route_lr=.03),
            dict(lr=.005,addr_lr=.03,route_lr=.03)]
    for seed in range(100,103):
        for i,changes in enumerate(variants,17 if secondary else 6):
            for m in ("ff","fl","hf","hl"):
                for job in transfer(f"v{i:02d}","cifar","cifar",m,seed,reps=range(3),
                                    W=best[0],L=best[1],phase="val"):
                    job.update(bench=False,export=False)
                    for k,v in changes.items():
                        if k!='steps' or not job.get('pretrain'):
                            job[k]=v
                    yield job


if __name__=='__main__':
    which = sys.argv[1]
    jobs = list({'pilot':pilot,'pilot1':pilot1,'val1':val1,'recheck':recheck,
                 'val2':lambda:val2(list(map(int,sys.argv[2:4]))),
                 'val3':lambda:val2([64,8],True)}[which]())
    Path(which+'.json').write_text(json.dumps(jobs,indent=1)+'\n')

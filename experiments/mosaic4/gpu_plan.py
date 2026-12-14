import json
import itertools
import sys
from pathlib import Path

DIGEST = 'aa87ea5bb979dabbd53eff710325cae5a22b727507c4a8b94807d8c2c5f82081'


def plan(path,methods,tasks=('c10','c11'),seeds=range(5),supports=range(3),budgets=(100,20)):
    jobs = [dict(method=m,task=t,seed=s,support=u,k=k)
            for k,s,u,t,m in itertools.product(budgets,seeds,supports,tasks,methods)
            if s==0 or m!='linear_q4']
    Path(path).write_text(json.dumps(dict(manifest=DIGEST,jobs=jobs)))


if __name__=='__main__':
    plan(sys.argv[1],sys.argv[2:])


def source(path, seeds, *, steps=300, population=16, pack=8, mode='free'):
    jobs = []
    for s,grow in itertools.product(seeds,(False,True)):
        config=dict(mode=mode,grow=grow,steps=steps,population=population,batch=64,pack=pack)
        jobs.append(dict(method='source',seed=s,config=config))
    Path(path).write_text(json.dumps(dict(manifest=DIGEST,jobs=jobs)))


def transfer(path, source_path, methods, tasks=('c10','c11'), supports=range(3),
             budgets=(100,20), adapt=None, mode='free'):
    source_plan = json.loads(Path(source_path).read_bytes())['jobs']
    refs = {(j['seed'],j['config']['grow']):f'{Path(source_path).stem}/{i:05d}.pt'
            for i,j in enumerate(source_plan)}
    seeds = sorted(set(s for s,_ in refs))
    jobs = [dict(method=m,task=t,seed=s,support=u,k=k,mode=mode,adapt=adapt or {},
                 source=refs[s,not m.endswith('_static')])
            for k,s,u,t,m in itertools.product(budgets,seeds,supports,tasks,methods)]
    Path(path).write_text(json.dumps(dict(manifest=DIGEST,jobs=jobs)))

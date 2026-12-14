"""Build immutable confirmation plans after release of the freeze and test manifest."""
from pathlib import Path
import argparse
import hashlib
import itertools
import json
import re
from gpu_plan import DIGEST

PAIRS=['free_grow','free_static','dag_grow','dag_static']
GRAPH=['random','fixed_grow','fixed_static','discrete_grow','discrete_static',
       'iii','untrained','damage','free_weights']
FLAT=['head_only','linear_q4']
CNN=['cnn','cnn_aug']
TASKS=[f'c{i:02d}' for i in range(12,20)]+['c10all']


def episode(m,t,s,r,k):
    row=dict(method=m,task=t,seed=s,support=r,k=k)
    if m in CNN+FLAT:
        return row
    row['adapt']=dict(candidates=32,pack=8,batch=256,reg=.1)
    folder='h01' if m.startswith('dag_') else 'f01'
    mode='dag' if folder=='h01' else 'spatial'
    if m=='iii':
        mode='iii'
    if m.startswith('fixed_'):
        mode='spatial_fixed'
    row['mode']=mode
    if m!='untrained':
        index=2*s+int(not m.endswith('_static') and m!='iii')
        row['source']=f'{folder}/{index:05d}.pt'
    return row


def queue():
    for group,k in enumerate((100,20,5,500,0),1):
        tasks=TASKS if k in (100,20,5) else ['c10all']
        supports=range(3) if k else [0]
        chunks=[PAIRS,GRAPH[:5],GRAPH[5:]+FLAT,CNN] if len(tasks)>1 else [PAIRS,GRAPH+FLAT+CNN]
        for chunk,methods in enumerate(chunks):
            seeds=[[s] for s in range(5)] if methods==CNN else [range(5)]
            for j,block in enumerate(seeds):
                name=f't{group}{chunk}{j}'
                jobs=[episode(m,t,s,r,k) for s,r,t,m in itertools.product(block,supports,tasks,methods)]
                yield name,jobs


def main():
    p=argparse.ArgumentParser()
    p.add_argument('freeze')
    p.add_argument('test',type=Path)
    p.add_argument('out',type=Path)
    args=p.parse_args()
    if not re.fullmatch('[0-9a-f]{7,40}',args.freeze):
        raise ValueError('freeze commit ID')
    digest=hashlib.sha256(args.test.read_bytes()).hexdigest()
    args.out.mkdir(exist_ok=True)
    for name,jobs in queue():
        payload=dict(manifest=DIGEST,test_sha256=digest,freeze_commit=args.freeze,jobs=jobs)
        (args.out/(name+'.ready')).write_text(json.dumps(payload,separators=(',',':')))
        print(name,len(jobs))


if __name__=='__main__':
    main()

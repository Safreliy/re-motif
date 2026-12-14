"""Rebuild ordered frozen job lists from the registered design without evaluation labels."""
from collections import Counter
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys

from audit_splits import require, manifest

GROUPS={'m':('static','frequency','local_static','local_frequency'),
        'v':('fixed','randomize','free','discrete'),
        'b':('linear_q4','cnn','cnn_aug','iv_static','iv_grow')}
ORDER=[(100,g) for g in 'mvb']+[(k,'m') for k in (20,500,0)]+list(product((20,500,0),'vb'))


def digest(rows):
    return sha256(json.dumps(rows,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def job(t,m,b,r,k,family):
    row=dict(id=f'{m}_{t}_{k}_{b}_{r}',task=t,k=k,bank=b,support=r,split='test',
             method=m,growth=False,spatial=False)
    if family=='b':
        if m in ('cnn','cnn_aug'):
            row.update(epochs=not k)
        elif m.startswith('iv_'):
            grow=m=='iv_grow'
            row.update(source=f'h01/{2*b+int(grow):05d}.pt',growth=grow)
        return row
    parent=m if family=='m' else 'frequency'
    length=512 if not k and t=='c10all' else 160
    row.update(source=f'b50/s_{parent}_{b}.pt',growth=parent.endswith('frequency'),
               spatial=not parent.startswith('local_'),steps=length,aug=m!='discrete',
               contiguous=True,epochs=not k)
    if m in ('free','randomize','discrete'):
        row['control']=m
    if m=='free':
        row['extra']=length
    if m=='fixed':
        row['fixed']=True
    elif m!='discrete':
        row['finish']='modal'
    return row


def audit(root):
    sealed=json.loads((root/'stages.json').read_bytes())
    tasks=manifest()['tasks']
    targets=sorted((t for t,x in tasks.items() if x['split']=='target'),key=lambda t:t=='c10all')
    targets=sorted(t for t in targets if t!='c10all')+['c10all']
    expected={}
    groups=Counter()
    predictions=Counter()
    covered=set()
    for (k,f),b in product(ORDER,range(5)):
        name=f't{k:03d}{f}{b}'
        jobs=[]
        selected=['c10all'] if k==500 else targets
        for t,r,m in product(selected,range(3 if k else 1),GROUPS[f]):
            key=t,k,b,r,m
            require(key not in covered,'duplicate')
            covered.add(key)
            rows=tasks[t]['support'][str(r)] if k else tasks[t]['fit']
            require(all(len(ids)>=k for ids in rows),'insufficient support')
            count=10000 if t=='c10all' else 500
            group=('C10' if t=='c10all' else 'C100')+('_K'+str(k) if k else '_full')
            groups[group]+=1
            predictions[group]+=count
            jobs.append(job(t,m,b,r,k,f))
        expected[name]=dict(rows=len(jobs),sha256=digest(jobs))
        require(expected[name]==sealed[name],name)
    require(list(sealed)==list(expected) and len(covered)==4290,'order or coverage')
    return dict(stages_sha256=sha256((root/'stages.json').read_bytes()).hexdigest(),
                stages=len(expected),jobs=dict(groups),predictions=dict(predictions),
                total_jobs=sum(groups.values()),total_predictions=sum(predictions.values()))


if __name__=='__main__':
    print(json.dumps(audit(Path(sys.argv[1])),indent=2))

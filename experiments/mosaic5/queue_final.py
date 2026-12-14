"""Build ordered paired source, confirmation and frozen evaluation plans.

Run from a plan directory. The generator does not execute jobs. Test jobs require
the freeze commit, the hash of the official index file, and hashes for the
immutable trained source models. Pass only the requested family and K.
"""
import argparse,json,re
from pathlib import Path
from queue_plan import transfer,plan

MATRIX=('static','frequency','local_static','local_frequency')
V_CONTROLS=('fixed','randomize','free','discrete')
BASELINES=('linear_q4','cnn','cnn_aug','iv_static','iv_grow')
TARGET=[f'c{i}' for i in range(12,20)]+['c10all']

def model_path(name,bank,source):
    return f'{source}/s_{name}_{bank}.pt'

def branches(width,pyramid,banks=range(5)):
    for b in banks:
        for name in MATRIX:
            yield dict(id=f's_{name}_{b}',method='source',bank=b,width=width,
                       spatial=not name.startswith('local'),growth=name.endswith('frequency'),
                       pyramid=pyramid,steps=3000,aug=True,grow=[200,400],
                       factory=dict(mode='frequency',audit=True))

def build(source,split,k,methods,banks=range(5),finish='modal'):
    if split=='confirm':
        assert k==100 and methods==MATRIX
        tasks=['c10','c11']
    else:
        assert split=='test' and k in (0,20,100,500)
        tasks=['c10all'] if k==500 else TARGET
    for b in banks:
        for task in tasks:
            for r in range(3 if k else 1):
                for name in methods:
                    extra={}
                    if name in MATRIX or name in V_CONTROLS:
                        origin=name if name in MATRIX else 'frequency'
                        steps=512 if k==0 and task=='c10all' else 160
                        extra.update(source=model_path(origin,b,source),spatial=not origin.startswith('local'),
                                     growth=origin.endswith('frequency'),aug=name!='discrete',
                                     steps=steps,contiguous=True,epochs=k==0)
                        if name=='fixed':
                            extra['fixed']=True
                        if name not in ('fixed','discrete') and finish!='st':
                            extra['finish']=finish
                        if name in ('free','randomize','discrete'):
                            extra['control']=name
                        if name=='free':
                            extra['extra']=steps
                    elif name.startswith('iv_'):
                        g=name=='iv_grow'
                        extra.update(source=f'h01/{2*b+int(g):05d}.pt',growth=g)
                    elif name in ('cnn','cnn_aug'):
                        extra['epochs']=k==0
                    elif name not in BASELINES:
                        raise ValueError(name)
                    yield transfer(name,task,b,r,k,split,**extra)

def check(rows,n):
    assert len(rows)==n and len(set(r['id'] for r in rows))==n
    return rows

def main():
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['source','confirm','test'])
    p.add_argument('--source',default='b50')
    p.add_argument('--width',type=int,choices=[48,64])
    p.add_argument('--pyramid',action='store_true')
    p.add_argument('--freeze')
    p.add_argument('--index-sha')
    p.add_argument('--lock',type=Path)
    p.add_argument('--k',type=int,choices=[0,20,100,500],default=100)
    p.add_argument('--family',choices=['m','v','b'],default='m')
    p.add_argument('--finish',choices=['modal','last','st'],default='modal')
    a=p.parse_args()
    assert re.fullmatch('[a-z][a-z0-9]+',a.source)
    if a.stage=='source':
        if a.width is None:
            p.error('supply a selected width')
        plan(a.source,check(list(branches(a.width,a.pyramid)),20),deterministic=True)
        return
    if not a.lock:
        p.error('a source/code lock JSON is required')
    lock=json.loads(a.lock.read_bytes())
    def write(name,jobs,**kwargs):
        required={j['source'] for j in jobs if 'source' in j}
        hashes={s:lock[s] for s in sorted(required)}
        hashes.update({f:h for f,h in lock.items() if f.endswith('.py')})
        assert all(re.fullmatch('[0-9a-f]{64}',h) for h in hashes.values())
        plan(name,jobs,expected_sha=hashes,deterministic=True,**kwargs)
    if a.stage=='confirm':
        write('q01',check(list(build(a.source,'confirm',100,MATRIX,finish=a.finish)),120))
        return
    assert re.fullmatch('[0-9a-f]{7,40}',a.freeze or '')
    assert re.fullmatch('[0-9a-f]{64}',a.index_sha or '')
    methods=dict(m=MATRIX,v=V_CONTROLS,b=BASELINES)[a.family]
    for b in range(5):
        n=len(methods)*(1 if a.k==500 else 9)*(3 if a.k else 1)
        jobs=check(list(build(a.source,'test',a.k,methods,[b],a.finish)),n)
        write(f't{a.k:03d}{a.family}{b}',jobs,freeze_commit=a.freeze,test_sha256=a.index_sha)

if __name__=='__main__':
    main()

# Validate the entire cartesian product without labels or training.
def validate_design():
    seen=set()
    counts={}
    for k in (100,20,500,0):
        for label,methods in zip('mvb',(MATRIX,V_CONTROLS,BASELINES)):
            jobs=list(build('b50','test',k,methods))
            for j in jobs:
                assert j['id'] not in seen
                seen.add(j['id'])
                if j['k']==0:
                    assert j['support']==0
                    assert j.get('epochs') or j['method'] in ('iv_static','iv_grow','linear_q4')
                if j.get('finish'):
                    assert j['method'] in MATRIX+('randomize','free')
                if j['method'] in MATRIX+V_CONTROLS:
                    assert j['steps']==(512 if j['task']=='c10all' and k==0 else 160)
            counts[k,label]=len(jobs)
    return counts

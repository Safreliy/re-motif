"""Check final queue coverage, paired budgets, and source isolation without torch."""
import argparse
from collections import defaultdict
import hashlib
from itertools import product
import json
from pathlib import Path

METHODS = ('ff','fl','hf','hl')
TUNED = ('head','mlp','cnn','free','scratch','random_bank')
FIXED = ('random_graph','rms','random_defs','rms_defs','cycled','frozen_map')
QUEUES = ('main','common_init','controls','equal1','equal16','domains','domain_controls',
          'secondary','splits','more_controls','wide','capacity')
SOURCE = tuple(range(12))
TARGET = tuple(range(16,20))


def axes(name):
    """Each group yields family, dataset, methods, seed count, repeats, shots, tasks."""
    if name=='main':
        yield name,'cifar',METHODS,20,5,(5,20,100),TARGET
    elif name in ('controls','more_controls'):
        seeds,reps,shots = (20,5,(20,)) if name=='controls' else (10,3,(5,100))
        for f in ('shared','discrete','control'):
            yield f,'cifar',(TUNED+FIXED if f=='control' else METHODS),seeds,reps,shots,TARGET
    elif name in ('equal1','equal16','secondary'):
        yield name,'cifar',METHODS,10,5,(20,),TARGET
    elif name=='common_init':
        yield name,'cifar',('fl','hl'),5,3,(20,),TARGET
    elif name=='splits':
        for i in range(3):
            yield 'split'+str(i+1),'cifar',METHODS,10,5,(20,),tuple(range(4*i,4*i+4))
    elif name=='wide':
        for w,l in product((128,256),(8,16)):
            yield f'wide{w}x{l}','cifar',METHODS,5,3,(20,),TARGET
    elif name=='capacity':
        for m in (32,128):
            yield f'capacity{m}','cifar',('hf','hl'),10,5,(20,),TARGET
    elif name in ('domains','domain_controls'):
        for d in ('mnist','fashion'):
            if name=='domains':
                yield name,d,METHODS,10,3,(10,50,200),(-1,)
            else:
                yield 'control',d,TUNED+FIXED[:2],5,3,(10,50,200),(-1,)
    else:
        raise ValueError(name)


def require(ok,*problem):
    if not ok:
        raise ValueError(problem)


def queue_digest(jobs):
    text = json.dumps(jobs,sort_keys=True,separators=(',',':'))
    return hashlib.sha256(text.encode()).hexdigest()


def validate(name,jobs):
    expect = set()
    for f,ds,methods,n,b,shots,tasks in axes(name):
        expect.update(product([f],[ds],methods,range(200,200+n),range(b),shots,tasks))
    sources,seen,used,ids = {},set(),set(),set()
    steps = defaultdict(int)
    for j in jobs:
        key,ds,m = j['id'],j['dataset'],j['method']
        require(key not in ids,'duplicate',key)
        ids.add(key)
        tasks = tuple(j['tasks'])
        if j.get('pretrain'):
            require(j['phase']=='source' and j['shot'] is None and j['steps']==1000,key)
            require(not j.get('source') and m in METHODS,key)
            sources[key] = j
            steps['source_steps'] += j['steps']
            continue
        require(j['phase']=='test' and not j.get('pretrain'),key)
        f,seed = j['family'],j['seed']
        require(j.get('train_head',True)==(f!='discrete'),key)
        require(j.get('common_init',False)==(f=='common_init'),key)
        require(not j.get('map_seeds'),key)
        steps['adapt_steps'] += j['steps']
        for t in tasks:
            cell = (f,ds,m,seed,j['rep'],j['shot'],t)
            require(cell not in seen,'duplicate',cell)
            seen.add(cell)
        if m in TUNED:
            require(not j.get('source'),key)
            require(m!='scratch' or len(tasks)==1,'joint scratch',key)
            continue
        source = j['source']
        lib = sources[source]
        used.add(source)
        require(lib['seed']==seed and lib['method']==('hl' if f=='shared' or m in FIXED else m),key)
        require(all(j[k]==lib[k] for k in ('W','L','M','K')),key)
        if ds=='cifar':
            targets = set(tasks)
            training = set(lib['tasks'])
            require(lib['dataset']=='cifar' and len(training)==12 and not targets&training,key)
            require(targets|training==set(SOURCE+TARGET),key)
        else:
            require(lib['dataset']==('mnist' if ds=='fashion' else 'fashion'),key)
    require(set(sources)==used,'unused source',set(sources)-used)
    require(seen==expect,'wrong cells',list(seen-expect)[:2],list(expect-seen)[:2])
    return dict(jobs=len(jobs),adapt_rows=len(seen),libraries=len(sources),
                **steps,sha256=queue_digest(jobs))


def summarize(root):
    out = {}
    for name in QUEUES:
        path = root/(name+'.json')
        if not path.exists():
            path = root/name/(name+'.json')
        out[name] = validate(name,json.loads(path.read_bytes()))
    return out


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--check',type=Path)
    args = p.parse_args()
    out = summarize(args.root)
    if args.check:
        require(out==json.loads(args.check.read_bytes()),'freeze mismatch')
    print(json.dumps(out,sort_keys=True,indent=2))

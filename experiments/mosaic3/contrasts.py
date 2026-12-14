"""Independent paired control comparisons. Only raw test rows are compared."""
import argparse
from collections import defaultdict
import itertools
import json
from pathlib import Path

if __package__:
    from . import recount, stats, verify_queues as v
else:
    import recount, stats, verify_queues as v


def index(rows,phase='test'):
    out = {}
    for r in rows:
        if r['phase']!=phase:
            continue
        k = (r['dataset'],r['shot'],r['config']['family'],r['method'],r['task'],r['seed'],r['rep'])
        if k in out:
            raise ValueError('duplicate key '+str(k))
        out[k] = r
    return out


def compare(source,ds,shot,a,b,nseed,nrep,ncomparisons,*,validation=False):
    tasks = (range(12,16) if validation else v.TARGET) if ds=='cifar' else (-1,)
    start = 100 if validation else 200
    table = []
    hashes = defaultdict(int)
    for key in itertools.product(tasks,range(start,start+nseed),range(nrep)):
        first,second = [source[(ds,shot)+model+key] for model in (a,b)]
        for side in ('support','query'):
            v.require(first[side]['ids_hash']==second[side]['ids_hash'],side,key)
        v.require(first['steps']==second['steps'],'steps',key)
        for m,row in zip(('a','b'),(first,second)):
            table.append(dict(row,method=m))
        hashes['pairs'] += 1
        if first['pred_hash']==second['pred_hash']:
            hashes['same_predictions'] += 1
        if 'library_hash' in first and 'library_hash' in second:
            hashes['both_have_library_hash'] += 1
            if first['library_hash']==second['library_hash']:
                hashes['same_library'] += 1
    levels,x = stats.cube(table,('a','b'))
    delta = stats.interval(x[...,0]-x[...,1],ncomparisons)
    return dict(levels=levels,first=list(a),second=list(b),hashes=dict(hashes),
                first_mean=float(x[...,0].mean()),second_mean=float(x[...,1].mean()),delta=delta)


def evaluate(root,series):
    names = dict(controls=['main','controls'],more_controls=['main','more_controls'],
                 domain_controls=['domains','domain_controls'],secondary=['main','secondary'],
                 capacity=['main','capacity'])[series]
    source = index(itertools.chain.from_iterable(recount.read_jobs(root/n) for n in names))
    if series=='secondary':
        return [compare(source,'cifar',20,('secondary',m),('main',m),10,5,4)
                for m in stats.METHODS]
    if series=='capacity':
        return [compare(source,'cifar',20,(f'capacity{n}',m),('main',m),10,5,4)
                for m,n in itertools.product(('hf','hl'),(32,128))]
    if series=='domain_controls':
        return {f'{ds}/{k}':[compare(source,ds,k,('domains','hl'),('control',m),5,3,8)
                             for m in v.TUNED+v.FIXED[:2]]
                for ds,k in itertools.product(('mnist','fashion'),(10,50,200))}
    shots,nseed,nrep = ((20,),20,5) if series=='controls' else ((5,100),10,3)
    table = {}
    for k in shots:
        table[k] = dict(baselines=[compare(source,'cifar',k,('main','hl'),('control',m),nseed,nrep,12)
                                   for m in v.TUNED+v.FIXED])
        for f in ('shared','discrete'):
            table[k][f] = [compare(source,'cifar',k,('main',m),(f,m),nseed,nrep,4)
                           for m in stats.METHODS]
    return table


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('series',choices=['controls','more_controls','domain_controls','secondary','capacity'])
    args = p.parse_args()
    print(json.dumps(evaluate(args.root,args.series),sort_keys=True,indent=2))

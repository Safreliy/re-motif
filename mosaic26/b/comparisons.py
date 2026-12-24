"""Descriptive cal contrasts for registered runs, always paired by initialization."""
import json
from pathlib import Path
from statistics import mean,stdev
from .ledger import read,SEEDS,require

CONTRASTS={
    'tree-mid':{'tree':1,'mid':-1},
    'spec-mid':{'spec':1,'mid':-1},
    'ab-tree':{'ab':1,'tree':-1},
    'ab-spec':{'ab':1,'spec':-1},
    'tree×spec':{'ab':1,'tree':-1,'spec':-1,'mid':1},
    'ab_aligned-ab':{'ab_aligned':1,'ab':-1},
    'abc-ab_aligned':{'abc':1,'ab_aligned':-1},
    'abc-abc_unaligned':{'abc':1,'abc_unaligned':-1},
    'abc-ab':{'abc':1,'ab':-1},
    'abc-dense':{'abc':1,'dense':-1},
    'abc-moe':{'abc':1,'moe':-1},
    'abc-mid':{'abc':1,'mid':-1},
    'abc-tree':{'abc':1,'tree':-1},
    'abc-spec':{'abc':1,'spec':-1},
    'abc-wide':{'abc':1,'wide':-1},
    'abc_residual-abc':{'abc_residual':1,'abc':-1},
    'abc32-dense32':{'abc32':1,'dense32':-1},
    'abc48-dense48':{'abc48':1,'dense48':-1},
}


def candidate(run):
    if run['series']=='central':
        return run['id']
    require(run['series']=='scale','unexpected horizon')
    require(run['id'] in ('abc','dense') and run['config']['scale'] in (32,48),'scale candidate')
    return run['id']+str(run['config']['scale'])


def paired(runs):
    index={(candidate(r),r['seed']):r for r in runs}
    require(len(index)==len(runs),'duplicate run')
    results=[]
    for label,coeff in CONTRASTS.items():
        values={}
        for seed in SEEDS:
            if all((k,seed) in index for k in coeff):
                group=[index[k,seed] for k in coeff]
                require(len({r['curve'][-1]['tokens'] for r in group})==1,'different byte count')
                values[seed]=sum(index[k,seed]['curve'][-1]['cal']*v for k,v in coeff.items())
        if values:
            results.append(dict(label=label,values=values,complete=set(values)==set(SEEDS),
                                avg=mean(values.values()),
                                sd=stdev(values.values()) if len(values)>1 else None))
    return results


def additional(base):
    extra=[]
    for folder in ('secondary','scale'):
        for p in sorted((base/folder).glob('*/*.jsonl')):
            r=read(p,series='central' if folder=='secondary' else 'scale')
            require(folder!='secondary' or r['id']=='abc_residual','unregistered alternative')
            extra.append(r)
    return extra


if __name__=='__main__':
    root=Path(__file__).parent
    main=[read(p) for p in sorted((root/'main').glob('*/*.jsonl'))]
    print(json.dumps(paired(main+additional(root)),indent=2,ensure_ascii=False))

"""Dev-only B estimates from saved rankings. Re-use identical cluster draws within domain."""
import argparse
import json
from pathlib import Path

import numpy as np

METRICS = ['ndcg10','recall50']


def rank_file(path):
    with path.open(encoding='utf8') as f:
        rows = [json.loads(line) for line in f]
    d = {r['id']:r for r in rows}
    if len(d)!=len(rows):
        raise ValueError(f'duplicate query ID in {path}')
    return d


def compare(folder,domain,variants,seeds,draws=10000,discrete=False):
    def load(group,variant):
        path = folder/group/'ranks'/f'{variant}.{domain}.jsonl'
        return rank_file(path)
    ref = load('.','base')
    ids = sorted(ref)
    family = 'family' if domain=='pg' else 'id'
    clusters = [ref[i][family] for i in ids]
    _,index = np.unique(clusters,return_inverse=True)
    n = int(index.max()+1)
    sampled = np.random.default_rng(808).integers(0,n,size=(draws,n))
    sizes = np.bincount(index)[sampled].sum(1)
    def values(rows):
        if rows.keys()!=ref.keys() or [rows[i][family] for i in ids]!=clusters:
            raise ValueError('unpaired queries')
        return np.array([[rows[i][k] for i in ids] for k in METRICS])
    def describe(a,b):
        result = {}
        for k,x,y in zip(METRICS,a.transpose(1,0,2),b):
            by_seed = x.mean(-1)
            delta = x.mean(0)-y
            diff = np.bincount(index,weights=delta)[sampled].sum(1)/sizes
            result[k] = dict(mean=by_seed.mean(),sd=by_seed.std(ddof=1),
                             seeds=by_seed.tolist(),delta=delta.mean(),
                             ci=np.quantile(diff,[.025,.975]).tolist())
        return result
    out = dict(queries=len(ref),clusters=n,draws=draws,variants={})
    for name in variants:
        initial = values(load('.',name))
        for mode in (('0','0.05') if discrete else ('bank','address','joint')):
            variant = name+'_'+mode
            def paths(seed):
                if discrete:
                    return f'discrete{seed}_{mode}',name
                return f'kd{seed}',variant
            tuned = np.stack([values(load(*paths(seed))) for seed in seeds])
            out['variants'][variant] = dict(kd_vs_initial=describe(tuned,initial),
                                             kd_vs_base=describe(tuned,values(ref)))
    return out


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('--discrete',action='store_true')
    args = p.parse_args()
    report = {d:compare(args.folder,d,['contiguous_intra_5','activity_response_5'],[808,809,810],discrete=args.discrete)
              for d in ['pg','fiqa']}
    print(json.dumps(report,indent=2))

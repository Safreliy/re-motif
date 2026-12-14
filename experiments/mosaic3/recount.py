"""Audit raw GPU rows, deduplicating batched jobs. Optional NumPy replay."""
import argparse
from collections import defaultdict
from functools import lru_cache
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

if __package__:
    from . import data, reference, stats
else:
    import data, reference, stats


def read_jobs(root):
    root = Path(root)
    if root.is_dir():
        gz = root/'logs.jsonl.gz'
        if gz.exists():
            root = gz
        else:
            folder = root/'logs' if (root/'logs').exists() else root
            for p in sorted(folder.glob('*.json')):
                yield json.loads(p.read_text())
            return
    with (gzip.open if root.suffix=='.gz' else open)(root,'rt') as f:
        for line in f:
            yield json.loads(line)


def check(condition, msg):
    if not condition:
        raise ValueError(msg)


def sha(v):
    return hashlib.sha256(v).hexdigest()


def verify_counts(rows, official=False):
    jobs = defaultdict(list)
    ids = set()
    groups = defaultdict(list)
    for r in rows:
        check(r['id'] not in ids, 'duplicate id '+r['id'])
        ids.add(r['id'])
        c = r['config']
        for k in ('dataset','phase','method','seed','rep','shot','steps'):
            check(c[k]==r[k],f"inconsistent {k} {r['id']}")
        if r['phase']=='test':
            check(official and r['freeze'],'test not authorized')
        jobs[c['id']].append(r)
        score = stats.validate_row(r)
        if not c.get('pretrain'):
            groups[(r['phase'],r['dataset'],r['shot'],r['method'])].append(score)
    total = defaultdict(int)
    for name,parts in jobs.items():
        cfg = parts[0]['config']
        check(sorted(cfg['tasks'])==sorted(r['task'] for r in parts),'tasks '+name)
        check(all(r['config']==cfg and r['train_s']==parts[0]['train_s'] for r in parts),'batch '+name)
        stage = 'source' if cfg.get('pretrain') else 'adapt'
        total[stage+'_steps'] += cfg['steps']
        total[stage+'_seconds'] += parts[0]['train_s']
    check(jobs, 'empty logs')
    return dict(rows=len(ids), jobs=len(jobs), **total,
                pooled_diagnostics={str(k):dict(n=len(v),mean=float(np.mean(v))) for k,v in groups.items()})


def verify_splits(rows, manifest, official_manifest=None):
    for r in rows:
        key = r['dataset']+'/'+str(max(r['task'],0))
        split = manifest[key]
        h = split['train'] if r['shot'] is None else split['support'][f"{r['shot']}/{r['rep']}"]
        check(h==r['support']['ids_hash'],'support '+r['id'])
        q = split['val'] if r['phase']!='test' else official_manifest[key]
        check(q==r['query']['ids_hash'],'query '+r['id'])


def pool(x, width):
    """Adaptive mean in float64, independent of torch preprocessing."""
    h,w = {64:(8,8),128:(8,16),256:(16,16)}[width]
    g = x.mean(1)/127.5-1
    def bins(n,m):
        return [slice(i*n//m,((i+1)*n+m-1)//m) for i in range(m)]
    return np.stack([g[:,a,b].mean((1,2)) for a in bins(g.shape[1],h)
                     for b in bins(g.shape[2],w)],axis=1)


@lru_cache(maxsize=16)
def query(root,ds,task,phase,width):
    x,y,ids = data.load(root,ds,max(0,task),'test' if phase=='test' else 'val')
    return pool(x,width), y, ids


def replay(root,folder,rows):
    folder = Path(folder)
    n_maps,n_examples,n_predictions,matched,changed = 0,0,0,0,0
    errors, live = [], []
    for r in rows:
        if not r.get('model'):
            continue
        g = json.loads((folder/'models'/r['model']).read_text())
        check(g['id']==r['id'],'model identity')
        src = r['config'].get('source')
        if src and r['method'] in stats.METHODS:
            lib = json.loads((folder/'libraries'/(src+'.json')).read_text())
            check(g['bank']==lib['bank'] and (not g['hier'] or g['defs']==lib['defs']),
                  'library changed '+r['id'])
        x,y,ids = query(root,r['dataset'],r['task'],r['phase'],g['W'])
        live.append(reference.paths(g)['inputs']/g['W'])
        n_maps += 1
        n_predictions += len(y)
        logits = np.concatenate([reference.infer(g,x[i:i+256]) for i in range(0,len(x),256)])
        pred = logits.argmax(1).astype('u1')
        for ex in g['examples']:
            i = np.searchsorted(ids,ex['id'])
            check(ids[i]==ex['id'] and int(y[i])==ex['y'],'image id or label')
            check(np.max(np.abs(x[i]-ex['x']))<1e-5,'input pooling')
            errors.append(float(np.max(np.abs(logits[i]-ex['logits']))))
            n_examples += 1
        matched += int(sha(pred.tobytes())==r['pred_hash'])
        changed += abs(int((pred==y).sum())-r['correct'])
    return dict(maps=n_maps,queries=n_predictions,examples=n_examples,
                hashes_matched=matched,sum_absolute_count_diff=changed,
                max_example_logit_error=max(errors,default=None),min_input_coverage=min(live,default=None))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('queue',type=Path)
    p.add_argument('--pilot',action='store_true',help='use original pilot manifest')
    p.add_argument('--data',type=Path,help='rerun exported networks from the original images')
    p.add_argument('--official-manifest',type=Path)
    args = p.parse_args()
    rows = list(read_jobs(args.queue))
    docs = Path(__file__).resolve().parents[2]/'docs'/'mosaic3'
    manifest = json.loads((docs/('splits.json' if args.pilot else 'splits-v2.json')).read_text())
    out = verify_counts(rows,bool(args.official_manifest))
    tests = json.loads(args.official_manifest.read_text()) if args.official_manifest else None
    verify_splits(rows,manifest,tests)
    if args.data:
        out['replay'] = replay(args.data,args.queue,rows)
    print(json.dumps(out,sort_keys=True,indent=2))


if __name__=='__main__':
    main()

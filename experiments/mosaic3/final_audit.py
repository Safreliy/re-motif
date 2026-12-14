"""Independent raw-log verification in the merged tree, after freeze.

Run with path to docs/mosaic3/operator, local data root and freeze git id.
No training modules are imported, no inference on a selected example subset.
"""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path

import numpy as np

if __package__:
    from . import paired, queries, recount, stats, verify_queues
else:
    import paired, queries, recount, stats, verify_queues

DOCS = Path(__file__).resolve().parents[2]/'docs'/'mosaic3'
require = verify_queues.require


def freeze_files():
    return {Path(name).name:h for h,name in
            (line.split() for line in (DOCS/'freeze.sha256').read_text().splitlines())}


def library_digest(library,hier):
    raw = np.asarray(library['bank'],dtype='<f4').tobytes()
    if hier:
        raw += np.asarray(library['defs'],dtype='<i8').tobytes()
    return recount.sha(raw)


def check_library(row,libraries):
    source = row['config'].get('source')
    if source is None:
        return
    m = row['method']
    if m in ('random_defs','rms','rms_defs'):
        return  # transformed controls have a different library
    library = libraries[source]
    if m=='cycled':
        ids = np.array(library['defs'])
        ids[:,1] = np.roll(ids[:,1],1,axis=0)
        library = dict(library,defs=ids.tolist())
    require(row['library_hash']==library_digest(library,m not in ('ff','fl')),'library hash',row['id'])


def validate_archives(root,freeze,q):
    """Verify queue identity, split hashes, per-query predictions and library bytes."""
    name = root.name
    jobs = json.loads((root/(name+'.json')).read_bytes())
    planned = json.loads((DOCS/'freeze-queues.json').read_bytes())[name]
    require(verify_queues.validate(name,jobs)==planned,'queue changed',name)
    expected = {j['id']:j for j in jobs}
    summary = json.loads((root/'summary.json').read_bytes())
    rows = list(recount.read_jobs(root))
    require(recount.sha(gzip.decompress((root/'logs.jsonl.gz').read_bytes()))==summary['sha256'],
            'archive SHA',name)
    counts = recount.verify_counts(rows,True)
    require(counts['jobs']==planned['jobs']==summary['jobs'],'job count',name)
    require(counts['source_steps']+counts['adapt_steps']==summary['steps'],'step count',name)
    require(sum(r['steps'] for r in rows)==summary['task_steps'],'task steps',name)
    recount.verify_splits(rows,json.loads((DOCS/'splits-v2.json').read_bytes()),q.manifest)
    hashes = freeze_files()
    source_sets = defaultdict(list)
    libs = {}
    for r in rows:
        cfg = r['config']
        for k,v in expected[cfg['id']].items():
            require(cfg[k]==v,'job setting',r['id'],k)
        for file,h in r['code'].items():
            require(hashes[file]==h,'source code changed',file,r['id'])
        if cfg.get('pretrain'):
            source_sets[cfg['id']].append((r['dataset'],r['task']))
            require(r['phase']=='source','source phase')
    for src in source_sets:
        libs[src] = json.loads((root/'libraries'/(src+'.json')).read_bytes())
    require(len(libs)==planned['libraries'],'library count')
    test = [r for r in rows if r['phase']=='test']
    require(len(test)==planned['adapt_rows'],'adaptation count')
    for r in test:
        require(r['freeze']==freeze,'wrong freeze id',r['freeze'])
        check_library(r,libs)
        r['audit'] = q.sensitivity(r,source_sets)
    pred = [r['audit'] for r in test]
    diagnostics = {k:sum(z[k] for z in pred) for k in pred[0]}
    return test,dict(records=len(rows),jobs=counts['jobs'],steps=summary['steps'],
                     labels=diagnostics,source_steps=counts['source_steps'],
                     adapt_steps=counts['adapt_steps'],source_s=counts['source_seconds'],
                     adapt_s=counts['adapt_seconds'])


def exposure(rows):
    result = {}
    for m in sorted({r['method'] for r in rows}):
        data = [r['audit'] for r in rows if r['method']==m]
        def summarize(key):
            ratios = [z[key+'_correct']/(z['n']-z[key+'_removed']) for z in data]
            return dict(accuracy=100*float(np.mean(ratios)),removed=sum(z[key+'_removed'] for z in data))
        result[m] = dict(full=100*float(np.mean([z['correct']/z['n'] for z in data])),
                         used=summarize('used'),all_train=summarize('all'))
    return result


def analyze(rows):
    out = {}
    groups = defaultdict(list)
    for r in rows:
        groups[(r['config']['family'],r['dataset'],r['shot'])].append(r)
    for (f,ds,shot),group in groups.items():
        key = f'{f}/{ds}/{shot}'
        methods = sorted({r['method'] for r in group})
        if set(methods)==set(stats.METHODS):
            table = paired.audit_factorial(group)
        else:
            levels,x = stats.cube(group,methods)
            table = dict(levels=levels,accuracy={m:stats.interval(x[...,i]) for i,m in enumerate(methods)},
                         classes=paired.by_class(group,levels,methods))
        if f=='main':
            table['q8'] = paired.q8(group)
        table['overlap'] = exposure(group)
        out[key] = table
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('data',type=Path)
    p.add_argument('freeze')
    p.add_argument('queues',nargs='*')
    p.add_argument('--out',type=Path)
    args = p.parse_args()
    freeze_files()
    q = queries.Queries(args.data,official=True)
    out = {}
    for name in args.queues or verify_queues.QUEUES:
        rows,summary = validate_archives(args.root/name,args.freeze,q)
        out[name] = dict(summary=summary,tables=analyze(rows))
    result = json.dumps(out,sort_keys=True,indent=2,allow_nan=False)
    if args.out:
        args.out.write_text(result+'\n')
    else:
        print(result)


if __name__=='__main__':
    main()

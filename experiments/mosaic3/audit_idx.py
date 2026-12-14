"""Factorial validation-only audit with independent RMS fingerprints from Windows."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import numpy as np

if __package__:
    from . import final_audit, recount, stats
else:
    import final_audit, recount, stats

check = recount.check
DOCS = final_audit.DOCS
METHODS = ('hl','rms_defs','random_defs','rms')


def fingerprints(root):
    archive = json.loads((DOCS/'audit-final/rms-win.json').read_bytes())['seeds']
    out, errors = {}, []
    for seed in range(200,210):
        path = Path('libraries')/f'main_cifar_hl_{seed}.json'
        raw = (root/'main'/path).read_bytes()
        check((root/'idx_bank'/path).read_bytes()==raw,'bank copy')
        source = json.loads(raw)
        rnd = archive[str(seed)]
        x = np.linalg.norm(np.asarray(rnd['scaled']),axis=1)
        y = np.linalg.norm(np.asarray(source['bank']),axis=1)
        errors.extend(abs(x-y))
        for m in METHODS:
            bank = rnd['scaled'] if m in ('rms','rms_defs') else source['bank']
            defs = rnd['defs'] if m in ('rms','random_defs') else source['defs']
            out[seed,m] = final_audit.library_digest(dict(bank=bank,defs=defs),True)
        check(out[seed,'hl']==rnd['source_hash'],'wrong source')
    check(len(set(out.values()))==40 and max(errors)<1e-6,'RMS fingerprint')
    return out,float(max(errors))


def inspect(root):
    folder = root/'idx_bank'
    fp,error = fingerprints(root)
    raw = (folder/'idx_bank.json').read_bytes()
    check(recount.sha(raw)=='05dcb14152beb2c282596c3c5d386ede234f77b4616b91357b86152c43f6ae0d','plan')
    jobs = {j['id']:j for j in json.loads(raw)}
    rows = list(recount.read_jobs(folder))
    counts = recount.verify_counts(rows)
    check(len(jobs)==counts['jobs']==len(rows)==800 and counts['adapt_steps']==160000,'count')
    check(jobs.keys()=={r['config']['id'] for r in rows},'key mismatch')
    recount.verify_splits(rows,json.loads((DOCS/'splits-v2.json').read_bytes()))
    grouped = defaultdict(list)
    pairs = {}
    code = final_audit.freeze_files()
    for r in rows:
        c = r['config']
        check(all(c[k]==v for k,v in jobs[c['id']].items()),'configuration')
        check(len(r['code'])==6 and all(code[k]==v for k,v in r['code'].items()),'trainer')
        check(r['phase']=='val' and r['shot']==50 and r['task']==-1 and c['steps']==200,'split')
        check(c['source']==f"main_cifar_hl_{r['seed']}" and c['W']==64 and c['L']==8,'source')
        check(fp[r['seed'],r['method']]==r['library_hash'],'applied fingerprint')
        check(r['stats']['params']==6144+650*int(c['train_head']),'number of trainable logits')
        check(r['stats']['map_breakdown']['head']==20800*int(c['train_head']),'readout bits')
        check(not c.get('map_seeds') and not c.get('common_init'),'map seed')
        key = r['dataset'],r['seed'],r['rep']
        desc = (r['support'],r['query'])
        check(pairs.setdefault(key,desc)==desc,'support/query pairing')
        tag = ('trained' if c['train_head'] else 'fixed')+'/'+r['method']
        grouped[r['dataset']].append(dict(r,method=tag))
    check(len(pairs)==100 and set(grouped)=={'mnist','fashion'},'factor levels')
    return grouped,dict(jobs=800,steps=160000,validation_predictions=sum(r['n'] for r in rows),
                        exact_fingerprints=len(rows),max_norm_error=error)


def audit(root):
    grouped,summary = inspect(root)
    modes = ('fixed','trained')
    names = [f'{tag}/{m}' for tag in modes for m in METHODS]
    results = {}
    directions = {'hl-rms':[1,0,0,-1], 'hl-rms_defs':[1,-1,0,0],
                  'hl-random_defs':[1,0,-1,0], 'bank':[.5,-.5,.5,-.5],
                  'definitions':[.5,.5,-.5,-.5], 'interaction':[1,-1,-1,1]}
    for domain,rows in grouped.items():
        levels,x = stats.cube(rows,names)
        check(levels==dict(task=[-1],seed=list(range(200,210)),rep=list(range(5))),'levels')
        check(all(r['n']==5000 and r['support']['n']==500 and r['batch']==128 for r in rows),'budget')
        contrasts = {}
        for i,mode in enumerate(modes):
            for k,direction in directions.items():
                contrasts[mode+'/'+k] = stats.interval(x[...,4*i:4*i+4]@direction,32)
        for i,variant in enumerate(METHODS):
            contrasts['fixed-trained/'+variant] = stats.interval(x[...,i]-x[...,i+4],32)
        results[domain] = dict(mean_pct=dict(zip(names,x.mean(axis=(0,1,2)).tolist())),
                               paired_pp=contrasts,bits={'fixed':4048,'trained':24848})
    return dict(summary=summary,domains=results)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    print(json.dumps(audit(p.parse_args().root),indent=2,sort_keys=True))

"""Independent validation audit. No queries to official test."""
from collections import Counter, defaultdict
import argparse
import json
from pathlib import Path
import numpy as np

if __package__:
    from . import final_audit, recount, stats
else:
    import final_audit, recount, stats

SPECS = {
    'direct_rms':('f111de674573689bcc67db0d6a79dbf0ca59aac34d24bb53e577958780871b3d',1512,4914),
    'scale':('9e327dda9e153daa033a275db3320df01aaffabb991654860dedeffd06422404',240,1440),
    'headless':('ba1899e0dca403455784daf23bde0f1608f24b769cb3aa7b0026a61f226bc235',432,1404)
}
check = recount.check


def read(root,name):
    folder = root/name
    raw = (folder/(name+'.json')).read_bytes()
    digest,jobs,n = SPECS[name]
    check(recount.sha(raw)==digest,'unexpected plan '+name)
    planned = {j['id']:j for j in json.loads(raw)}
    rows = list(recount.read_jobs(folder))
    totals = recount.verify_counts(rows)
    totals.pop('pooled_diagnostics')
    check(totals['jobs']==len(planned)==jobs and len(rows)==n,'incomplete queue')
    recount.verify_splits(rows,json.loads((final_audit.DOCS/'splits-v2.json').read_bytes()))
    keys = Counter((k,t) for k,c in planned.items() for t in c['tasks'])
    check(keys==Counter((r['config']['id'],r['task']) for r in rows),'job keys')
    files = {}
    for path in (folder/'libraries').glob('*.json'):
        if name!='scale':
            check(path.read_bytes()==(root/'val2'/'libraries'/path.name).read_bytes(),path.name)
        files[path.stem] = json.loads(path.read_bytes())
    selected = []
    code = final_audit.freeze_files()
    for r in rows:
        c = r['config']
        plan = planned[c['id']]
        check(len(r['code'])==6 and all(code[k]==h for k,h in r['code'].items()),'code hash')
        check(all(c[k]==v for k,v in plan.items()),'plan settings')
        if c.get('pretrain'):
            check(name=='scale' and r['phase']=='source' and c['tasks']==list(range(12)),'source')
            continue
        check(r['phase']=='val' and c['train_head']==(name!='headless'),'phase/head')
        check(c['tasks']==([12,13,14,15] if r['dataset']=='cifar' else [-1]),'task IDs')
        v = c.get('variant','own')
        cell = c.get('cell',r['method'])
        positions = c['W']*c['L']
        logits = positions*((8 if cell[0]=='h' else 64)+(4 if cell[1]=='l' else 0))
        head = c['C']*(c['W']+1)*int(c['train_head'])
        check(r['stats']['params']==len(c['tasks'])*(logits+head),'actual trainable parameters')
        check(r['stats']['map_breakdown']['head']==32*head,'head cost')
        if name!='scale':
            check(c['source']==f"v08_cifar_{cell if v=='own' else 'hl'}_{r['seed']}",'library key')
        if v in ('own','shared','cycled'):
            final_audit.check_library(r,files)
        selected.append(r)
    totals['libraries'] = len(files)
    totals['validation_predictions'] = sum(r['n'] for r in selected)
    return totals,selected


def audit(root,queues):
    out,grid = {},defaultdict(lambda:defaultdict(list))
    fingerprints = {}
    for name in queues:
        out[name],rows = read(root,name)
        for r in rows:
            c = r['config']
            cell = c.get('cell',r['method'])
            variant = c.get('variant','own')
            label = f"{r['dataset']}/{c['W']}x{c['L']}/{cell}"
            mode = name+'/'+variant
            grid[label][mode].append(dict(r,method=mode))
            # Same source and randomization across tasks, shapes and trainable/fixed readouts.
            if name!='scale':
                key = (cell,variant,r['seed'])
                check(fingerprints.setdefault(key,r['library_hash'])==r['library_hash'],'library drift')
    check(len(grid)==32,'shape count')
    reports = {}
    for key,runs in sorted(grid.items()):
        methods = sorted(runs)
        lv,x = stats.cube([r for group in runs.values() for r in group],methods)
        check(lv['seed']==[100,101,102] and lv['rep']==[0,1,2],'missing paired starts')
        check(x.shape[:3]==((4 if key.startswith('cifar/') else 1),3,3),'shape')
        acc = {m:x[...,i] for i,m in enumerate(methods)}
        shared = 'direct_rms/own' if key.endswith('/hl') else 'direct_rms/shared'
        pairs = [(shared,m) for m in methods if m.startswith('direct_rms/') and m!=shared]
        if 'scale/own' in acc:
            pairs.extend((m,'scale/own') for m in sorted({'direct_rms/own',shared}))
        bits = None
        if 'headless/own' in acc:
            cfg = runs['headless/own'][0]['config']
            bits = {n:1408+n*(8*cfg['C']+5*cfg['W']*cfg['L']) for n in (1,16,100)}
            for m in methods:
                if m.startswith('headless/'):
                    pairs.append((m,m.replace('headless','direct_rms')))
                    if m!='headless/own':
                        pairs.append(('headless/own',m))
        reports[key] = dict(accuracy={m:float(a.mean()) for m,a in acc.items()},
                            headless_total_bits=bits,comparisons={
            a+' - '+b:stats.interval(acc[a]-acc[b]) for a,b in pairs})
    return dict(summary=out,cells=reports)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--queues',nargs='+',default=list(SPECS),choices=list(SPECS))
    args = p.parse_args()
    check('direct_rms' in args.queues,'direct_rms is the reference')
    print(json.dumps(audit(args.root,args.queues),indent=2,sort_keys=True))

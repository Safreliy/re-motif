"""Summarize all paired CPU shape runs and compare W64 L8 validation to GPU."""
import argparse
import json
import gzip
import base64
import numpy as np
from pathlib import Path

if __package__:
    from . import recount,stats
else:
    import recount,stats


def device_compare(rows,verification,data=None):
    rows = [r for r in rows if r['W']==64 and r['L']==8]
    gpu = [r for r in recount.read_jobs(verification) if r['config'].get('family')=='shared']
    results = {}
    models = {}
    if data is not None:
        with gzip.open(verification/'models.jsonl.gz','rt') as f:
            for line in f:
                net = json.loads(line)
                models[net['id']] = net
    for m in stats.METHODS:
        def keyed(group):
            pairs = [(tuple(r[k] for k in stats.FACTORS),r) for r in group if r['method']==m]
            recount.check(len(pairs)==len(dict(pairs))==36,'missing or duplicate')
            return dict(pairs)
        a,b = keyed(rows),keyed(gpu)
        recount.check(a.keys()==b.keys(),'support difference')
        same = 0
        subset = dict(rows=0,queries=0,different=0,correct_cpu_only=0,correct_gpu_only=0)
        for k,r in a.items():
            recount.check(r['active_hash']==b[k]['library_hash'] and r['steps']==b[k]['steps'],'library')
            same += int(r['pred_hash']==b[k]['pred_hash'])
            if data is None or b[k]['id'] not in models:
                continue
            x,y,_ = recount.query(data,'cifar',r['task'],'val',64)
            net = models[b[k]['id']]
            g = recount.reference.infer(net,x).argmax(-1).astype('u1')
            c = np.frombuffer(base64.b64decode(r['pred_b64']),np.uint8)
            recount.check(recount.sha(g.tobytes())==b[k]['pred_hash'],'gpu prediction SHA')
            recount.check(recount.sha(c.tobytes())==r['pred_hash'],'cpu prediction SHA')
            subset['rows']+=1
            subset['queries']+=len(y)
            subset['different']+=int((c!=g).sum())
            subset['correct_cpu_only']+=int(((c==y)&(g!=y)).sum())
            subset['correct_gpu_only']+=int(((c!=y)&(g==y)).sum())
        paired = [dict(r,method=label) for label,group in [('cpu',a),('gpu',b)] for r in group.values()]
        _,x = stats.cube(paired,('cpu','gpu'))
        results[m] = dict(replayed_subset=subset,pairs=len(a),identical_prediction_hashes=same,
                          cpu=float(x[...,0].mean()),gpu=float(x[...,1].mean()),
                          delta=stats.interval(x[...,0]-x[...,1],4))
    return results


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('cpu',type=Path)
    p.add_argument('gpu',type=Path)
    p.add_argument('--data',type=Path)
    args = p.parse_args()
    if (args.cpu/'logs.jsonl.gz').exists():
        cpu = recount.read_jobs(args.cpu)
    else:
        cpu = (r for f in args.cpu.glob('64x8_*.json') for r in json.loads(f.read_bytes()))
    print(json.dumps(device_compare(cpu,args.gpu,args.data),sort_keys=True,indent=2))

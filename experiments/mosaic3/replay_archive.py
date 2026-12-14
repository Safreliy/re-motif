"""Run exported model archives directly with NumPy and independent raw pooling."""
import argparse
import base64
import gzip
import json
from pathlib import Path

import numpy as np

if __package__:
    from . import final_audit, recount, reference
else:
    import final_audit, recount, reference


def check_geometry(net,row):
    """Compare exported connectivity to reported structural diagnostics."""
    check = recount.check
    w = net['W']
    routes = np.asarray(net['routes'])
    diag = row['diagnostics']
    s = reference.paths(net)
    check(s['inputs']==diag['live_inputs'],'reachable input count')
    check(sum(x>0 for x in s['per_class'])==diag['live_classes'],'live class count')
    check(np.bincount(routes.ravel(),minlength=4).tolist()==diag['route_hist'],'route histogram')
    check((routes!=np.asarray(net['initial_routes'])).mean()==diag['route_changed'],'route changes')
    check((routes>=2).mean()==diag['bridge'],'bridge share')
    geometry = list(reference.wiring(net))
    dist = np.abs(np.asarray([a for a,b in geometry])-np.arange(w))
    check(np.abs(np.minimum(dist,w-dist).mean()-diag['distance'])<1e-12,'route distance')
    if net['hier'] and diag['live_placements']==routes.size:
        count = np.bincount(np.asarray(net['indices']).ravel())
        p = count[count>0]/count.sum()
        check(len(p)==diag['macro']['types'],'type count')
        check(abs(np.sum(-p*np.log2(p))-diag['macro']['entropy'])<1e-12,'macro entropy')
    if not net['train_head']:
        target = np.eye(net['C'])[np.arange(w)%net['C']]
        target /= np.sqrt(target.sum(0))
        check(np.max(np.abs(net['head']-target))<1e-6 and not any(net['bias']),'fixed head')
    return s


def score(net,r,data):
    x,y,ids = recount.query(data,r['dataset'],r['task'],r['phase'],net['W'])
    scores = np.concatenate([reference.infer(net,x[k:k+256]) for k in range(0,len(x),256)])
    pred = scores.argmax(1).astype(np.uint8)
    same = recount.sha(pred.tobytes())==r['pred_hash']
    correct = int((pred==y).sum())
    differences = []
    if not same and r.get('pred_b64'):
        gpu = np.frombuffer(base64.b64decode(r['pred_b64']),np.uint8)
        for i in np.flatnonzero(gpu!=pred):
            differences.append(dict(model=net['id'],id=int(ids[i]),cpu=int(pred[i]),gpu=int(gpu[i]),
                                    label=int(y[i]),gap=float(scores[i,pred[i]]-scores[i,gpu[i]])))
    errors = []
    for e in net.get('examples',[]):
        i = np.searchsorted(ids,e['id'])
        recount.check(ids[i]==e['id'] and y[i]==e['y'],'example index')
        recount.check(np.max(np.abs(e['x']-x[i]))<1e-5,'example pooling')
        errors.append(float(np.max(np.abs(e['logits']-scores[i]))))
    return same,correct,differences,errors


def verify(root,data):
    lookup = {r['id']:r for r in recount.read_jobs(root) if r.get('model')}
    aggregates = {}
    differences = []
    with gzip.open(root/'models.jsonl.gz','rt') as f:
        for line in f:
            net = json.loads(line)
            r = lookup.pop(net['id'])
            if r.get('library_hash'):
                recount.check(final_audit.library_digest(net,net['hier'])==r['library_hash'],
                              'export library '+r['id'])
            geometry = check_geometry(net,r)
            same,correct,diff,errors = score(net,r,data)
            key = '/'.join(map(str,[r['config'].get('family',r['phase']),r['dataset'],r['shot'],r['method']]))
            v = aggregates.setdefault(key,dict(maps=0,queries=0,matching_hashes=0,
                                               cpu_correct=0,gpu_correct=0,min_inputs=net['W'],
                                               min_per_class=net['W'],examples=0,max_logit_error=0.,
                                               width=net['W'],different_predictions=0))
            v['maps'] += 1
            v['queries'] += r['n']
            v['matching_hashes'] += int(same)
            v['cpu_correct'] += correct
            v['gpu_correct'] += r['correct']
            v['min_inputs'] = min(v['min_inputs'],geometry['inputs'])
            v['min_per_class'] = min(v['min_per_class'],*geometry['per_class'])
            v['examples'] += len(errors)
            v['max_logit_error'] = max([v['max_logit_error']]+errors)
            if not same and not r.get('pred_b64'):
                v['different_predictions'] = None
            elif v['different_predictions'] is not None:
                v['different_predictions'] += len(diff)
            differences.extend(diff)
    recount.check(not lookup and aggregates,'not all models present')
    return dict(groups=aggregates,differences=differences)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive_root',type=Path)
    p.add_argument('data',type=Path)
    args = p.parse_args()
    print(json.dumps(verify(args.archive_root,args.data),sort_keys=True,indent=2))

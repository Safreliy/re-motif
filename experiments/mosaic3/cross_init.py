"""Validation-only factorial CPU run to separate support, initialization and bank."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import itertools
import json
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from cross_shape import TASKS, Mosaic, check, derived, get_data, sha

BANKS = list(range(200,210))
LEVELS = list(range(3))
JOBS = list(itertools.product(BANKS, LEVELS, LEVELS))


def train(job):
    (bank, rep, start), data, operator, out, deadline = job
    path = out/f'{bank}_{rep}_{start}.json'
    if path.exists():
        return
    torch.set_num_threads(1)
    source = operator/'main'/'libraries'/f'main_cifar_hl_{bank}.json'
    tables = {k:torch.tensor(v) for k,v in json.loads(source.read_bytes()).items()}
    x,y,ids = get_data(data,64,rep)
    xq,_,qids = get_data(data,64,-1)
    seeds = [derived('cross-init',t,start) for t in TASKS]
    net = Mosaic(W=64,L=8,K=16,M=8,T=4,C=5,hier=True,route='learned',
                 library=tables,map_seed=seeds)
    trainable = dict(net.named_parameters())
    check(set(trainable)=={'head','bias','route_logits','addr_logits'},'parameters')
    initial = {k:sha(v.detach().numpy().tobytes()) for k,v in trainable.items()}
    opt = torch.optim.Adam([dict(params=[v],lr=.1 if k.endswith('logits') else .02)
                            for k,v in trainable.items()])
    t0 = time.monotonic()
    for step in range(200):
        if step%20==0 and time.time()>deadline:
            return
        opt.zero_grad(set_to_none=True)
        logits = net(x,tau=.25**(step/199))
        loss = F.cross_entropy(logits.flatten(0,1),y.flatten())*4
        loss.backward()
        opt.step()
    elapsed = time.monotonic()-t0
    with torch.inference_mode():
        check(all(torch.equal(v,tables[k]) for k,v in net.library().items()),'bank')
        scores = net.compile_hard()(xq)
        check(torch.isfinite(scores).all() and torch.equal(scores,net(xq,selection='hard')),'hard')
        pred = scores.argmax(-1).numpy()
    row = dict(bank=bank,rep=rep,start=start,seeds=seeds,init=initial,
               library=sha(source.read_bytes()),support=ids,query=qids,
               pred=pred.tolist(),steps=200,seconds=elapsed,torch=str(torch.__version__))
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(row))
    tmp.replace(path)



def rates(a):
    # axes bank, support, start, task, image
    metrics = {}
    for key,axis in [('support',1),('start',2),('bank',0)]:
        x = a.swapaxes(axis,0)
        i,j = np.triu_indices(len(x),1)
        metrics[key] = float(100*np.mean(x[i]!=x[j]))
    i,j = np.triu_indices(9,1)
    mask = (i//3!=j//3)&(i%3!=j%3)
    flat = a.reshape(len(a),9,4,500)
    metrics['support_start'] = float(100*np.mean(flat[:,i[mask]]!=flat[:,j[mask]]))
    for k,l in [('support','start'),('support','bank'),('bank','start'),('support_start','support')]:
        metrics[k+'-'+l] = metrics[k]-metrics[l]
    return metrics


def intervals(pred, calculator):
    from stats import t_critical
    n = len(pred)
    full = calculator(pred)
    omit = [calculator(np.delete(pred,i,axis=0)) for i in range(n)]
    out = {}
    for name,mean in full.items():
        loo = np.array([r[name] for r in omit])
        se = float(loo.std()*np.sqrt(n-1))
        width = t_critical(n-1,.05)*se
        out[name] = dict(mean=mean,se=se,lo=mean-width,hi=mean+width,df=n-1,
                         leave_one_bank_out=loo.tolist())
    return out


def common(operator):
    import base64
    from recount import read_jobs
    result = np.full((5,2,3,4,500),-1,dtype=np.int8)
    fingerprints = {}
    for j,series in enumerate(('common_init','main')):
        for r in read_jobs(operator/series):
            if not (r['phase']=='test' and r['method']=='hl' and r['shot']==20
                    and r['seed'] in BANKS[:5] and r['rep'] in LEVELS):
                continue
            cfg = r['config']
            check(bool(cfg.get('common_init'))==(j==0) and not cfg.get('map_seeds'),'unexpected start')
            raw = base64.b64decode(r['pred_b64'])
            check(sha(raw)==r['pred_hash'],'common hash')
            key = (r['seed']-200,r['rep'],r['task']-16)
            b,s,t = key
            check((result[b,j,s,t]<0).all(),'duplicate row')
            result[b,j,s,t] = np.frombuffer(raw,'u1')
            fp = [r['library_hash'],r['support']['ids_hash'],r['query']['ids_hash']]
            check(fingerprints.setdefault(key,fp)==fp,'unmatched data')
    for b in BANKS[:5]:
        files = [(operator/n/'libraries'/f'{n}_cifar_hl_{b}.json').read_bytes()
                 for n in ('common_init','main')]
        check(files[0]==files[1],'source files differ')
    check((result>=0).all(),'common incomplete')
    i,j = np.triu_indices(3,1)

    def compare(x):
        v = (x[:,:,i]!=x[:,:,j]).mean(axis=(0,2,3,4))*100
        return dict(support=float(v[0]),main=float(v[1]),main_minus_common=float(v[1]-v[0]))
    return intervals(result,compare)


def summarize(rows,root,operator):
    from data import load
    a = np.full((10,3,3,4,500),-1,dtype=np.int8)
    for r in rows:
        b,s,i = r['bank']-200,r['rep'],r['start']
        check((a[b,s,i]<0).all(),'duplicate')
        a[b,s,i] = r['pred']
        check(r['steps']==200,'partial')
    check(a.min()>=0 and a.max()<5,'invalid')
    for k,n in [('query',1),('support',3),('init',3),('library',10)]:
        check(len({json.dumps(r[k]) for r in rows})==n,k)
    for axis,field,values in [('start','init',LEVELS),('bank','library',BANKS),('rep','support',LEVELS)]:
        for v in values:
            check(len({json.dumps(r[field]) for r in rows if r[axis]==v})==1,field)
    for key in ('addr_logits','route_logits','head'):
        check(len({r['init'][key] for r in rows})==3,key)
    overlaps = []
    for t in TASKS:
        supports = [set(load(root,'cifar',t,'train',20,s)[2].tolist()) for s in LEVELS]
        q = set(load(root,'cifar',t,'val')[2].tolist())
        check(not q.intersection(set.union(*supports)),'validation leakage')
        overlaps.extend(len(x&y) for x,y in itertools.combinations(supports,2))
    return dict(steps=sum(r['steps'] for r in rows),elapsed_sum_s=sum(r['seconds'] for r in rows),
                queries=int(a.size),support_overlap_of_100=overlaps,
                validation=rates(a),intervals=intervals(a,rates),official_common_init=common(operator))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('data','operator','out'):
        p.add_argument(k,type=Path)
    p.add_argument('--workers',type=int,default=3)
    args = p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    archive = args.out/'rows.jsonl.gz'
    if archive.exists():
        with gzip.open(archive,'rt') as f:
            rows = list(map(json.loads,f))
        print(json.dumps(summarize(rows,args.data,args.operator),indent=2))
        raise SystemExit
    deadline = time.time()+900
    with ProcessPoolExecutor(args.workers) as pool:
        for i,_ in enumerate(pool.map(train,[(j,args.data,args.operator,args.out,deadline) for j in JOBS])):
            if (i+1)%10==0:
                print(i+1,flush=True)

    rows = [json.loads((args.out/f'{b}_{r}_{i}.json').read_text()) for b,r,i in JOBS]
    summary = summarize(rows,args.data,args.operator)
    raw = ''.join(json.dumps(r)+'\n' for r in rows).encode()
    archive.write_bytes(gzip.compress(raw,mtime=0))
    (args.out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')

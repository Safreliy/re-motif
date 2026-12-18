"""Real Qwen4 pilot, run from E:/MosaicXIX."""
import argparse
import hashlib
import json
import os
import shutil
import time
from pathlib import Path
import torch
from .fit import initialize, fit, evaluate


def digest(path):
    with path.open('rb') as f:
        h=hashlib.sha256()
        for chunk in iter(lambda:f.read(2**20),b''):
            h.update(chunk)
        return h.hexdigest()


def pruned_teacher(eye,centers):
    mask=torch.zeros_like(eye['coef'])
    mask[centers]=1
    return dict(eye,coef=mask)


def main(argv=None):
    from mosaic19.model19 import load_experts
    parser=argparse.ArgumentParser()
    for key,default in dict(layer=0,k=64,s=2,rank=0,seed=19,steps=64,batch=128,limit=8192).items():
        parser.add_argument('--'+key,type=int,default=default)
    parser.add_argument('--lr',type=float,default=.0001)
    parser.add_argument('--geometry',action='store_true')
    parser.add_argument('--tag',default='')
    parser.add_argument('--data',default='data')
    parser.add_argument('--refit',type=Path,help='prior bank summary')
    parser.add_argument('--q4',type=int,help='hybrid: q4 centres, remaining q3')
    parser.add_argument('--diagonal-control',action='store_true')
    parser.add_argument('--dp6',action='store_true')
    parser.add_argument('--network-dp',action='store_true')
    args=parser.parse_args(argv)
    if args.network_dp:
        if args.tag!='_B7' or args.s!=2 or args.data!='data':
            parser.error('network DP6 requires --tag _B7 --s 2 --data data')
        args.dp6=True
    hybrid=args.q4 is not None or args.dp6
    if args.dp6:
        if args.refit or args.q4 is not None or args.geometry or args.rank:
            parser.error('DP6 is a fresh hybrid with fixed precision plan')
        from . import dp
        plan=dp.calibration_plan(args.layer) if args.network_dp else dp.read_plan(args.layer,full=Path(args.data)==Path('data/full'))
        args.k=len(plan['centers'])
    if args.diagonal_control and (args.refit or not hybrid or not args.tag):
        parser.error('diagonal control requires q4, fresh model and tag')
    if args.q4 is not None and (args.rank or args.geometry or not 0<=args.q4<args.k):
        parser.error('hybrid requires rank=0 and energy centres with 0<=q4<k')
    if args.refit and (args.geometry or not args.tag):
        parser.error('refit needs unique --tag and no --geometry')
    torch.cuda.reset_peak_memory_stats()
    layer=f'L{args.layer:02}'
    base=f'{layer}_K{args.k:03}_S{args.s}'
    name=base+f'_R{args.rank}'+('_A' if args.geometry else '')+args.tag
    if args.q4 is not None:
        name+=f'_q4x{args.q4}'
    if args.dp6:
        name=layer+'_B7' if args.network_dp else name+'_dp6'
    out=Path('runs/bank')/(name+'.pt')
    report=Path('summaries')/('bank_'+name+'.json')
    for path in (out,report):
        path.parent.mkdir(parents=True,exist_ok=True)
    if shutil.disk_usage('.').free < 14*2**30:
        raise RuntimeError('insufficient disk reserve')
    log=dict(args=dict(vars(args),refit=str(args.refit) if args.refit else None),torch=str(torch.__version__),gpu=torch.cuda.get_device_name(),
             pid=os.getpid(),inputs={})
    print(name,log,flush=True)
    seen=set()
    def read(split):
        path=Path(args.data)/f'{layer}_{split}.pt'
        d=torch.load(path,map_location='cpu',weights_only=True)
        assert int(d['layer'])==args.layer
        docs=list(map(str,d['doc']))
        assert seen.isdisjoint(docs)
        seen.update(docs)
        n=min(args.limit,len(docs))
        labels=sorted(set(docs[:n]))
        lut={key:i for i,key in enumerate(labels)}
        log['inputs'][split]=dict(tokens=n,docs=labels,sha256=digest(path))
        sample=tuple(d[z][:n].cuda() for z in ('x','ids','p','y'))
        return sample,torch.tensor([lut[t] for t in docs[:n]],device='cuda')
    cal,_=read('calibration')
    train,_=read('train')
    dev,doc=read('dev')
    weights=dict(zip(('gate','up','down'),load_experts('model',args.layer,device='cuda')))
    e=len(weights['gate'])
    log['freq']=train[1].flatten().bincount(minlength=e).tolist()
    eye=dict(weights,ids=torch.arange(e,device='cuda')[:,None],coef=torch.ones(e,1,device='cuda'))
    log['identity']=evaluate(eye,dev,doc)
    print('identity',log['identity']['expert_nmse'],flush=True)
    if log['identity']['expert_nmse']>.001:
        raise ValueError('teacher mismatch')
    if args.refit:
        prior=json.loads(args.refit.read_text(encoding='utf8'))
        if any(prior['args'][key]!=getattr(args,key) for key in ('layer','k','s','rank')):
            raise ValueError('refit shape or layer mismatch')
        if prior['args'].get('q4')!=args.q4:
            raise ValueError('refit quantization mismatch')
        path=Path(prior['path'])
        if path.resolve()==out.resolve() or digest(path)!=prior['sha256']:
            raise ValueError('refit must preserve existing checkpoint')
        for split in log['inputs']:
            if prior['inputs'][split]['docs']!=log['inputs'][split]['docs']:
                raise ValueError('refit requires matching document sets')
        b=torch.load(path,map_location='cuda',weights_only=True)
        centers=torch.tensor(prior['centers'],device='cuda')
        log['prior_sha256']=prior['sha256']
    elif args.dp6:
        if plan['calibration_sha256']!=log['inputs']['calibration']['sha256'] or plan['tokens']!=len(cal[0]):
            raise ValueError('DP allocation calibration mismatch')
        centers=torch.tensor(plan['centers'],device='cuda')
        b,centers=initialize(weights,cal,args.k,args.s,centers)
        log['dp_plan']=plan
    elif args.geometry:
        path=Path('runs/geometry')/(base+'.pt')
        m=torch.load(path,map_location='cuda',weights_only=True)
        centers=m['centers'].long()
        b=dict(ids=m['ids'].long(),coef=m['coef'].float(),
               **{n:v[centers] for n,v in weights.items()})
        log['geometry_sha256']=digest(path)
    else:
        b,centers=initialize(weights,cal,args.k,args.s)
    # Retained-center pruning without renormalizing router probabilities.
    prune=pruned_teacher(eye,centers)
    freq=train[1].flatten().bincount(minlength=e)
    log['pruned']=evaluate(prune,dev,doc,freq)
    del weights,eye,cal,prune
    log['centers']=centers.tolist()
    if hybrid:
        from .hybrid import encode,expand,calibrate
        if args.refit:
            state=b
        else:
            log['unquantized']=evaluate(b,dev,doc,freq)
            b['gain']=torch.ones(b['gate'].shape[:2],device='cuda')
            if args.dp6:
                state=dp.encode(b,plan)
                expand=dp.decode
            else:
                state=encode(b,args.q4)
        b=expand(state)
        from .hybrid import diagonal
        log['quant_pruned']=evaluate(diagonal(b,centers,False),dev,doc,freq)
    log['initial']=evaluate(b,dev,doc,freq)
    torch.cuda.synchronize()
    start=time.perf_counter()
    if hybrid:
        trained,log['history']=calibrate(b,train,args.steps,args.batch,args.seed,args.lr)
    else:
        trained,log['history']=fit(b,train,args.steps,args.batch,args.rank,args.seed,args.lr)
    torch.cuda.synchronize()
    log['train_seconds']=time.perf_counter()-start
    log['trained']=evaluate(trained,dev,doc,freq)
    log['delta_gate_l2']=(trained['gate'].float()-b['gate'].float()).norm().item()
    if hybrid:
        log['trained_no_sharing']=evaluate(diagonal(trained,centers),dev,doc,freq)
        if args.diagonal_control:
            keep=diagonal(b,centers,False)['coef'].bool()
            torch.cuda.synchronize()
            start=time.perf_counter()
            diag,history=calibrate(b,train,args.steps,args.batch,args.seed,args.lr,keep=keep)
            torch.cuda.synchronize()
            log['diag_seconds']=time.perf_counter()-start
            log['diag_history']=history
            log['diag_trainable']=diag['gain'].numel()+len(centers)
            log['trained_diagonal']=evaluate(diag,dev,doc,freq)
        log['delta_gain_l2']=(trained['gain']-b['gain']).norm().item()
        trained=dict(state,gain=trained['gain'],coef=trained['coef'])
    log['allocated']=torch.cuda.max_memory_allocated()
    log['reserved']=torch.cuda.max_memory_reserved()
    log['ids']=trained['ids'].tolist()
    log['coef']=trained['coef'].tolist()
    log['payload']={n:v.numel()*v.element_size() for n,v in trained.items()}
    log['trainable']=sum(v.numel() for v in trained.values() if v.is_floating_point())
    if hybrid:
        log['trainable']=trained['gain'].numel()+trained['coef'].numel()
    tmp=out.with_suffix('.partial')
    torch.save({n:v.detach().cpu().contiguous().clone() for n,v in trained.items()},tmp)
    if args.dp6:
        from .analyze import FP8
        expected=plan['weight_bytes']+args.k*2048+256*args.s*12
        if sum(log['payload'].values())!=expected or tmp.stat().st_size*3>FP8:
            raise ValueError('DP bank storage budget exceeded')
    tmp.replace(out)
    log.update(path=out.as_posix(),sha256=digest(out),bytes=out.stat().st_size)
    tmp=report.with_suffix('.partial')
    tmp.write_text(json.dumps(log,allow_nan=False),encoding='utf8')
    tmp.replace(report)
    print(report,log['initial']['moe_nmse'],log['trained']['moe_nmse'],log['train_seconds'])


if __name__=='__main__':
    main()

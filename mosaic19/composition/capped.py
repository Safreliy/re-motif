"""After exact summation, test a dynamic call budget on a decoded hybrid bank."""
import argparse
import json
from pathlib import Path
import torch
from .bench import load, relative, sha, timing
from .core import reduce


def schedule(r,p,ids,c,k,cap):
    n=len(r)
    links=ids[r].flatten(1)
    coef=(p[...,None]*c[r]).flatten(1)
    if cap is None:
        bank,perm=links.flatten().sort()
        tok=perm//links.size(1)
        a=coef.flatten()[perm]
    else:
        dense=coef.new_zeros(n,k).scatter_add_(1,links,coef)
        if cap==0:
            # Exact occupied union, retaining cancellations.
            used=torch.zeros_like(dense,dtype=torch.bool).scatter_(1,links,True)
        else:
            best=dense.abs().topk(cap,1,sorted=False).indices
            used=torch.zeros_like(dense,dtype=torch.bool).scatter_(1,best,True)
            used &= dense!=0
        bank,tok=used.T.contiguous().nonzero(as_tuple=True)
        a=dense[tok,bank]
    ends=bank.new_zeros(k).scatter_add_(0,bank,torch.ones_like(bank)).cumsum(0,dtype=torch.int32)
    return bank,tok,a,ends


def run(x,gu,d,gain,plan):
    b,t,a,ends=plan
    pair=torch._grouped_mm(x.index_select(0,t),gu.mT,offs=ends)
    g,u=pair.chunk(2,dim=1)
    h=torch.nn.functional.silu(g)*u
    h=(h.float()*gain.index_select(0,b)).to(h.dtype)
    out=torch._grouped_mm(h,d.mT,offs=ends)
    return reduce(out,t,a,len(x))


@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('path',type=Path)
    parser.add_argument('--layer',type=int,default=0)
    parser.add_argument('--data',type=Path,default=Path('data/full'))
    parser.add_argument('--reps',type=int,default=11)
    args=parser.parse_args()
    layer=f'L{args.layer:02d}'
    assert layer in args.path.stem
    dev=args.data/f'{layer}_dev.pt'
    data=load(dev)
    assert data['layer']==args.layer
    state=torch.load(args.path,weights_only=True,map_location='cuda')
    if args.path.stem.endswith('_dp6') or any(f'gate_q{b}' in state for b in (2,5,6)):
        from mosaic19.bank.dp import decode
    else:
        from mosaic19.bank.hybrid import expand as decode
    bank=decode(state)
    del state
    assert bank['gate'].shape==bank['up'].shape==bank['down'].mT.shape
    assert bank['gain'].shape==bank['gate'].shape[:2]
    assert 0<=bank['ids'].min() and bank['ids'].max()<len(bank['gain'])
    gu=torch.cat([bank.pop('gate'),bank.pop('up')],1)
    d,gain=bank['down'],bank['gain']
    ids,c=bank['ids'].long(),bank['coef'].float()
    assert gu.dtype==d.dtype==torch.bfloat16
    result=dict(map_sha=sha(args.path),dev_sha=sha(dev),gpu=torch.cuda.get_device_name(),
                torch=str(torch.__version__),k=len(d),s=ids.size(1),rows=[])
    for cap in (None,0,12,10,8,7,6):
        row=dict(cap=cap,docs={})
        outputs=[]
        for start in range(0,len(data['ids']),1024):
            x,r,p,y=(data[key][start:start+1024].cuda() for key in ('x','ids','p','y'))
            def plan():
                return schedule(r,p,ids,c,len(d),cap)
            if start==0:
                row.update(n_timed=len(x),full=timing(lambda:run(x,gu,d,gain,plan()),args.reps),
                           schedule_ms=timing(plan,args.reps)['ms'])
            dispatch=plan()
            pred=run(x,gu,d,gain,dispatch)
            outputs.append(pred)
            target=(p[...,None]*y.float()).sum(1)
            vals=torch.stack([(pred-target).square().sum(1),target.square().sum(1),
                              torch.bincount(dispatch[1],minlength=len(x))],1)
            for doc,(err,energy,calls) in zip(data['doc'][start:start+len(x)],vals.tolist()):
                totals=row['docs'].setdefault(str(doc),[0.,0.,0,0])
                totals[0]+=err
                totals[1]+=energy
                totals[2]+=int(calls)
                totals[3]+=1
        out=torch.cat(outputs)
        if cap is None:
            naive=out
        err,base,count,n=map(sum,zip(*row['docs'].values()))
        row.update(tokens=n,calls=count/n,moe_nmse=err/base,rel_naive=relative(out,naive))
        print(cap,row['calls'],row['moe_nmse'],row['full']['ms'],flush=True)
        result['rows'].append(row)
    dst=Path('summaries',f'capped_{args.path.stem}.json')
    dst.write_text(json.dumps(result,allow_nan=False))


if __name__=='__main__':
    main()

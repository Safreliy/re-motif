"""Concatenated gate/up and grouped GEMM. Fixed bank, exact live route selection."""
import argparse
import json
from pathlib import Path
import torch
from .bench import load, sha, relative, timing
from .core import dispatch, reduce


def precompute(ids,coef,k):
    # One extra plane makes cancellation and zero-value edges visible.
    table=coef.new_zeros(len(ids),2,k)
    table[:,0].scatter_add_(1,ids,coef)
    table[:,1].scatter_(1,ids,1.)
    return table.flatten(1)


def lookup(table,r,p):
    n=len(r)
    # The two planes correspond to weighted coefficients and occupancy.
    gathered=table[r].view(n,r.shape[1],2,-1)
    alpha=(p[...,None]*gathered[:,:,0]).sum(1)
    used=gathered[:,:,1].sum(1).T.contiguous()
    b,t=used.nonzero(as_tuple=True)
    groups=(used>0).sum(1,dtype=torch.int32).cumsum(0,dtype=torch.int32)
    return t,alpha[t,b],groups


def fused(x,gu,d,plan):
    t,a,groups=plan
    pair=torch._grouped_mm(x.index_select(0,t),gu.mT,offs=groups)
    g,u=pair.chunk(2,dim=-1)
    act=torch.nn.functional.silu(g)*u
    y=torch._grouped_mm(act,d.mT,offs=groups)
    return reduce(y,t,a,len(x))


def pack(weights):
    g,u,d=weights
    return torch.cat((g,u),1),d.contiguous()


@torch.inference_mode()
def main():
    from mosaic19.model19 import load_experts
    parser=argparse.ArgumentParser()
    parser.add_argument('--layer',type=int,default=0)
    parser.add_argument('--reps',type=int,default=15)
    parser.add_argument('--path',type=Path)
    args=parser.parse_args()
    stem=f'L{args.layer:02d}_K064_S2_R0'
    path=args.path or Path(f'runs/bank/{stem}.pt')
    dev=Path(f'data/L{args.layer:02d}_dev.pt')
    obj=load(path)
    data=load(dev)
    assert data['layer']==args.layer and obj.get('left') is None
    assert f'L{args.layer:02d}' in path.stem
    teacher=pack(load_experts('model',args.layer,device='cuda'))
    bank=pack(tuple(obj[key].cuda() for key in ('gate','up','down')))
    k=len(bank[0])
    ids,c=obj['ids'].cuda().long(),obj['coef'].cuda().float()
    table=precompute(ids,c,k)
    rows=[]
    for n in sorted({1,128,min(1024,len(data['ids']))}):
        x,r,p,y=(data[key][:n].cuda() for key in ('x','ids','p','y'))
        ref=(p[...,None]*y.float()).sum(1)
        for mode in ('teacher','naive','union','lookup'):
            gu,d=teacher if mode=='teacher' else bank
            def schedule():
                if mode=='lookup':
                    return lookup(table,r,p)
                return dispatch(r,p,ids,c,len(gu),mode,True)
            def run():
                return fused(x,gu,d,schedule())
            full=timing(run,args.reps)
            overhead=timing(schedule,args.reps)
            plan=schedule()
            out=fused(x,gu,d,plan)
            if mode=='naive':
                naive=out
            if mode=='union':
                union=out
                original=plan
            if mode=='lookup':
                for v,w in zip(plan,original):
                    torch.testing.assert_close(v,w,rtol=1e-5,atol=1e-6)
            row=dict(n=len(r),mode=mode,calls=len(plan[0])/len(r),full=full,
                     schedule_ms=overhead['ms'],vs_capture=relative(out,ref),
                     vs_naive=None if mode=='teacher' else relative(out,naive),
                     vs_union=relative(out,union) if mode=='lookup' else None)
            rows.append(row)
            print(n,mode,row['calls'],full['ms'],flush=True)
    result=dict(map_sha=sha(path),dev_sha=sha(dev),table_bytes=table.nbytes,rows=rows,
                gpu=torch.cuda.get_device_name(),torch=str(torch.__version__))
    dst=Path('summaries',f'fused_{path.stem}.json')
    dst.write_text(json.dumps(result,allow_nan=False))


if __name__=='__main__':
    main()

"""Separate floating point merging error from recomputation effects."""
import argparse
from pathlib import Path
import json
import torch
from .bench import load, relative, sha
from .core import dispatch, evaluate, reduce


def check(x,r,p,ids,c,bank):
    k = len(bank[0])
    # Assign each contribution its (token,component) key, independent of scheduling.
    indices = ids[r].flatten(1)
    key = torch.arange(len(x),device=x.device)[:,None]*k+indices
    weights = (p[...,None]*c[r]).flatten(1)
    plans = [dispatch(r,p,ids,c,k,m) for m in ('naive','union')]
    values = [evaluate(x.index_select(0,t),bank,groups) for t,_,groups in plans]
    def codes(plan):
        tok,_,groups = plan
        return tok*k+torch.tensor([i for i,n in groups for _ in range(n)],device=x.device)
    nk,uk = map(codes,plans)
    torch.testing.assert_close(nk.sort().values,key.flatten().sort().values)
    torch.testing.assert_close(uk.sort().values,key.unique())
    lut = torch.zeros(len(x)*k,dtype=torch.long,device=x.device)
    lut[uk] = torch.arange(len(uk),device=x.device)
    shared = values[1][lut[nk]]
    out = [reduce(v,t,a,len(x)) for v,(t,a,_) in zip(values,plans)]
    same = reduce(shared,*plans[0][:2],len(x))
    direct = (values[1][lut[key]].double()*weights[...,None].double()).sum(1)
    coef = direct.new_zeros(len(x),k).scatter_add_(1,indices,weights.double())
    ref = reduce(values[1],plans[1][0],coef.flatten()[uk],len(x))
    return dict(total=relative(out[1],out[0]),fixed_values_fp32=relative(out[1],same),
                fixed_values_fp64=relative(ref,direct),recompute=relative(same,out[0]),
                raw=relative(values[0].float(),shared.float()),
                changed=float((values[0]!=shared).float().mean()))


@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('path',type=Path)
    parser.add_argument('--layer',type=int,default=0)
    args=parser.parse_args()
    dev=Path(f'data/L{args.layer:02d}_dev.pt')
    data=load(dev)
    obj=load(args.path)
    assert f'L{args.layer:02d}' in args.path.stem and obj.get('left') is None
    x,r,p=(data[key][:128].cuda() for key in ('x','ids','p'))
    ids,c=obj['ids'].long().cuda(),obj['coef'].float().cuda()
    bank=tuple(obj[key].cuda() for key in ('gate','up','down'))
    result=dict(dev_sha=sha(dev),map_sha=sha(args.path),n=len(x))
    result['bf16']=check(x,r,p,ids,c,bank)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    result['bf16_no_reduced']=check(x,r,p,ids,c,bank)
    torch.backends.cuda.matmul.allow_tf32=False
    result['fp32']=check(x.float(),r,p,ids,c,tuple(q.float() for q in bank))
    dst=Path('summaries',f'precision_{args.path.stem}.json')
    dst.write_text(json.dumps(result,allow_nan=False))
    print(result)


if __name__=='__main__':
    main()

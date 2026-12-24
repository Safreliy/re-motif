"""Cal-only diagnostic of two uses of a Tree matrix. No optimizer or updates."""
import argparse
import json
from pathlib import Path
from types import MethodType
import torch
import torch.nn.functional as F
from .model import LM
from .train import digest, read

CAL='c81394a5284f80a0e55bf17d80cb797e46a514c2222314885d0bcb9ba1fe850c'


def traced_bank(ff,z):
    groups=list(z[...,:ff.shared].unflatten(-1,(12,-1)).unbind(-2))
    h=groups[0]
    for j in range(2):
        u=h+groups[j+1]
        node=ff.node
        w=node.projection_weight()
        if torch.is_grad_enabled():
            w.retain_grad()
            ff.calls.append(w)
        raw=F.silu(node.V(F.linear(node.U(u),w)))
        if ff.link=='residual':
            raw=raw+u
        if torch.is_grad_enabled():
            ff.power.append(torch.stack([x.detach().square().mean() for x in (u,raw,groups[8+j])]))
        h=raw*ff.gain[j]+u*ff.skip[j]
        groups[8+j]=groups[8+j]+h
    return torch.stack(groups,-2).flatten(-2).unflatten(-1,(24,-1))


def objective(m,xy):
    z,_=m(xy[:,:-1])
    return F.cross_entropy(z.transpose(1,2),xy[:,1:],reduction='none').mean(1)


def cosine(a,b):
    return F.cosine_similarity(a.flatten(),b.flatten(),dim=0,eps=1.e-20).item()


def diagnose(m,batches,length):
    device=batches[0].device
    layers=[b.ff for b in m.blocks]
    with torch.no_grad():
        ref=objective(m,batches[0])
    for ff in layers:
        assert ff.depth==2 and ff.halves and ff.link in ('sum','residual') and ff.reuse
        ff.gain=torch.ones(2,device=device,requires_grad=True)
        ff.skip=torch.zeros(2,device=device,requires_grad=True)
        ff.calls=[]
        ff.power=[]
        ff.bank=MethodType(traced_bank,ff)
    with torch.no_grad():
        torch.testing.assert_close(objective(m,batches[0]),ref,atol=0,rtol=0)
    base=[]
    grads=[None]*len(layers)
    weights=sum(len(xy) for xy in batches)
    for xy in batches:
        loss=objective(m,xy)
        base.append(loss.detach())
        (loss.sum()/weights).backward()
        for i,ff in enumerate(layers):
            assert len(ff.calls)==2
            both=torch.stack([w.grad for w in ff.calls])
            grads[i]=both if grads[i] is None else grads[i]+both
            ff.calls.clear()
    rows=[]
    for i,(ff,g) in enumerate(zip(layers,grads)):
        power=torch.stack(ff.power).view(len(batches),2,3)
        frac=power.new_tensor([len(xy)/weights for xy in batches])
        rms=(power*frac[:,None,None]).sum(0).sqrt()
        rows.append(dict(layer=i,cosine=cosine(*g),norm=g.flatten(1).norm(dim=1).tolist(),
                         gain_grad=ff.gain.grad.tolist(),skip_grad=ff.skip.grad.tolist(),
                         rms_input_raw_target=rms.tolist()))
    n=len(m.interlayer_bank.global_rows)
    total=sum(g[:,:n].sum(0) for g in grads)
    global_grad=m.interlayer_bank.global_rows.grad
    torch.testing.assert_close(total,global_grad,rtol=1.e-4,atol=1.e-6)
    cross=[cosine(g[:,:n].sum(0),total-g[:,:n].sum(0)) for g in grads]
    def per_doc(v):
        return torch.cat(v).reshape(-1,4096//length).mean(1)
    original=per_doc(base)
    changes={}
    with torch.no_grad():
        for label,gain,skip in [('drop_both',(0,0),0),('drop_second',(1,0),0),
                                ('negative',(1,1),-.05),('positive',(1,1),.05),
                                ('weaker',(0.95,0.95),0),('stronger',(1.05,1.05),0)]:
            for ff in layers:
                ff.skip.fill_(skip)
                ff.gain.copy_(ff.gain.new_tensor(gain))
            change=per_doc([objective(m,xy) for xy in batches])-original
            changes[label]=dict(mean=change.mean().item(),docs=change.tolist())
        masks=[ff.spec.mask.clone() for ff in layers]
        for label,gain in [('drop_a',1.),('drop_both_and_a',0.)]:
            for ff in layers:
                ff.skip.zero_()
                ff.gain.fill_(gain)
                ff.spec.mask.zero_()
            change=per_doc([objective(m,xy) for xy in batches])-original
            changes[label]=dict(mean=change.mean().item(),docs=change.tolist())
        for ff,mask in zip(layers,masks):
            ff.spec.mask.copy_(mask)
            del ff.bank,ff.gain,ff.skip,ff.calls,ff.power
    return dict(base=original.tolist(),layers=rows,global_vs_peers=cross,
                global_additivity=(total-global_grad).abs().max().item(),changes=changes)


if __name__=='__main__':
    torch.set_num_threads(2)
    p=argparse.ArgumentParser()
    p.add_argument('checkpoint',type=Path)
    p.add_argument('cal',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--sha',required=True)
    p.add_argument('--device',default='cuda')
    p.add_argument('--docs',type=int,default=16)
    p.add_argument('--batch',type=int,default=8)
    a=p.parse_args()
    assert digest(a.checkpoint)==a.sha and 1<=a.docs<=64
    state=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    cfg=state['config']
    assert cfg['transfer']=='shared_aligned'
    m=LM(**cfg)
    m.load_state_dict(state['model'])
    m=m.to(a.device).eval()
    del state
    torch.backends.cuda.matmul.allow_tf32=False
    data,cal_sha=read(a.cal,'cal',a.device)
    assert cal_sha==CAL
    length=cfg['length']
    batches=data.view(-1,4097)[:a.docs].unfold(1,length+1,length).reshape(-1,length+1).long().split(a.batch)
    result=diagnose(m,batches,length)
    result.update(config=cfg,weights=a.sha,cal_sha=cal_sha,precision='fp32',
                  docs=a.docs,batch=a.batch,device=a.device,code=digest(Path(__file__)))
    with a.out.open('x') as out:
        print(json.dumps(result,allow_nan=False),file=out)

"""Small CPU equivalence checks. No evaluation on held-out data."""
import json
import torch
from .model import LM


def trial(depth,link):
    torch.manual_seed(26)
    m=LM('full',128,2,64,depth,link,transfer='shared_aligned',halves=True)
    opt=torch.optim.AdamW(m.parameters(),lr=.001)
    t=torch.randint(256,(4,65))
    for step in range(1,7):
        opt.zero_grad(set_to_none=True)
        z,aux=m(t[:,:-1])
        loss=torch.nn.functional.cross_entropy(z.flatten(0,1),t[:,1:].flatten())
        (loss+.01*aux).backward()
        opt.step()
        m.update(opt,step,6)
    ff=m.blocks[0].ff
    calls=[]
    handle=ff.node.register_forward_hook(lambda *args:calls.append(1))

    def run(reuse):
        calls.clear()
        ff.reuse=reuse
        opt.zero_grad(set_to_none=True)
        x=torch.randn(4,64,128,generator=torch.Generator().manual_seed(7),requires_grad=True)
        y,a=ff(x)
        (y.square().mean()+.01*a).backward()
        assert len(calls)==depth*(1 if reuse else 2)
        # Only the first stage participates in the isolated FF call.
        bank=m.interlayer_bank
        return ([y.detach(),x.grad,bank.global_rows.grad,bank.stage_rows[0].grad]+
                [p.grad for p in ff.parameters()])

    unique=run(True)
    repeated=run(False)
    handle.remove()
    for u,r in zip(unique,repeated):
        assert u.abs().max()>0
        torch.testing.assert_close(u,r,atol=2e-6,rtol=1e-4)
    diffs=[(u-r).abs().max().item() for u,r in zip(unique,repeated)]
    ff.reuse=True
    with torch.no_grad():
        y=m(t[:,:-1])[0]
        ff.depth=0
        tree_delta=(m(t[:,:-1])[0]-y).abs().max().item()
        ff.depth=depth
        ff.spec.mask.zero_()
        spec_delta=(m(t[:,:-1])[0]-y).abs().max().item()
        assert min(tree_delta,spec_delta)>0
    return dict(depth=depth,link=link,output=diffs[0],grad=max(diffs[1:]),
                tree_delta=tree_delta,spec_delta=spec_delta)


if __name__=='__main__':
    torch.set_num_threads(2)
    for depth in (1,2,4):
        for link in ('sum','residual','gated'):
            print(json.dumps(trial(depth,link)))

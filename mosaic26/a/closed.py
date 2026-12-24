"""Probe reductions at exactly zero contrast, CPU only."""
import json
import torch
from mosaic26.b.model import FF


def make(kind):
    torch.manual_seed(25)
    return FF(512,kind,2,'sum',True,38,kind=='spec')


def run(dtype):
    base,alt = make('mid'),make('spec')
    for name,w in base.named_parameters():
        assert torch.equal(w,dict(alt.named_parameters())[name])
    assert not alt.spec.mask.any() and not alt.spec.delta.count_nonzero()
    gen = torch.Generator().manual_seed(2500)
    source = torch.randn(2,256,512,generator=gen)
    target = torch.randn(2,256,512,generator=gen)
    def probe(ff):
        x = source.clone().requires_grad_()
        with torch.autocast('cpu',dtype=torch.bfloat16,enabled=dtype=='bf16'):
            y,b = ff(x)
            loss = (y.float()*target).mean()+.01*b
        loss.backward()
        return dict(logits=y.detach(),input_grad=x.grad,
                    **{k:w.grad for k,w in ff.named_parameters()})
    a,b = probe(base),probe(alt)
    assert not b['spec.delta'].count_nonzero()
    metrics = {}
    for k,v in a.items():
        diff = v.float()-b[k].float()
        metrics[k]=dict(changed=int(diff.count_nonzero()),total=v.numel(),
                        max_abs=diff.abs().max().item(),relative_norm=(diff.norm()/v.float().norm()).item())
    # Hold upstream values fixed to isolate the split reduction itself.
    v = source[:,:,:12*32].unflatten(-1,(12,32))
    w = target[:,:,:12*32].unflatten(-1,(12,32))
    direct = (v*w).sum(-1)
    pairs = (v*w).unflatten(-1,(2,16)).sum(-1).sum(-1)
    metrics['reduction_example'] = int((direct!=pairs).sum())
    return metrics


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps({dtype:run(dtype) for dtype in ('fp32','bf16')},indent=2))

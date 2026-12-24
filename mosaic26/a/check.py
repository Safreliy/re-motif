"""Numerical tests for selective contrasts. CPU only."""
import copy
import torch
from .halves import Halves


def check(width):
    p = Halves()
    base = torch.nn.Parameter(torch.randn(4,12))
    opt = torch.optim.AdamW([base,p.delta],lr=.01,betas=(.9,.95))
    x = torch.randn(8,12,width,requires_grad=True)
    gates = torch.randn(8,4,requires_grad=True)
    target = torch.randn_like(x)
    def forward(reuse):
        recipe = p(base)
        z = x.view(8,24,width//2)
        if reuse:
            out = z*(gates@recipe).unsqueeze(-1)
        else:
            out = sum(z*(gates[:,i:i+1]*recipe[i]).unsqueeze(-1) for i in range(4))
        return out.view_as(x)
    def advance(i):
        opt.zero_grad()
        out = forward(True)
        (out-target).square().mean().backward()
        opt.step()
        with torch.no_grad():
            before = forward(True)
            p.update(base,opt,i,18)
            assert torch.equal(before,forward(True))
    for i in range(1,9):
        advance(i)
    snapshot = copy.deepcopy((base.detach(),p.state_dict(),opt.state_dict()))
    for i in range(9,19):
        advance(i)
    expected = forward(True).detach()
    with torch.no_grad():
        base.copy_(snapshot[0])
    p.load_state_dict(snapshot[1])
    opt.load_state_dict(snapshot[2])
    for i in range(9,19):
        advance(i)
    assert torch.equal(expected,forward(True)) and int(p.mask.sum()) == 12
    p.eval()
    def probe(reuse):
        out = forward(reuse)
        grads = torch.autograd.grad((out-target).square().mean(),(base,p.delta,gates,x))
        return (out,)+grads
    a,b = probe(True),probe(False)
    assert torch.count_nonzero(a[2]) == 12
    for v,w in zip(a,b):
        torch.testing.assert_close(v,w,atol=2e-6,rtol=1e-5)
    p.mask.zero_()
    assert not torch.equal(forward(True),expected)
    return [float((v-w).detach().abs().max()) for v,w in zip(a,b)]


if __name__ == '__main__':
    torch.set_num_threads(2)
    torch.manual_seed(26)
    for width in (40,44,128,144,160,176,208,224):
        print(width,check(width))

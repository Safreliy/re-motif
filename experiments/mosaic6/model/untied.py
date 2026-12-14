"""Same-depth control with one independent tensor per call site, fixed routes."""
import torch
from torch import nn
from torch.nn import functional as F
from . import Mosaic


class Untied(Mosaic):
    def __init__(self,seed,**config):
        super().__init__(seed,**config)
        if self.inner!='untied' or self.gain!=1.:
            raise ValueError('control is paired to unit-gain silu')
        kernels = []
        for root in self.initial:
            p = self.defs[root]['left']
            kernels.append([self.defs[p]['left'],self.defs[p]['right'],self.defs[root]['right']])
        order = torch.tensor(kernels).view(self.levels,-1,3).transpose(1,2).reshape(-1)
        self.bank = nn.Parameter(self.bank.detach().index_select(0,order))

    def _set(self,name,routes):
        if list(routes)!=self.initial:
            raise ValueError('untied control has no rerouting')
        super()._set(name,routes)
        ids = getattr(self,'_ids_'+name)
        ids[:,:3] = torch.arange(len(self.bank),device=ids.device).view_as(ids[:,:3])

    def _phi(self,x,kind='P'):
        return F.silu(x)

    def proposals(self,task_id,count,*args,**kwargs):
        if count:
            raise ValueError('untied control requires count=0')
        return []

    def component(self,type_id,x):
        raise ValueError('untied kernels are site-specific')

    def _edited(self,task_id):
        raise ValueError('untied kernels are site-specific')


def check():
    from . import build,restore
    torch.manual_seed(730)
    x = torch.randn(2,3,32,32,dtype=torch.float64)
    a = build(dict(inner='silu'),6).add_task('source',5,2)
    b = build(dict(inner='untied'),6).add_task('source',5,2)
    b = restore(b.export())
    a.double().eval()
    b.double().eval()
    u,v = a(x,'source'),b(x,'source')
    torch.testing.assert_close(u,v,atol=0,rtol=0)
    g = torch.randn_like(u)
    u.backward(g)
    v.backward(g)
    grad = torch.zeros_like(a.bank)
    grad.index_add_(0,a.masks()['source'][:,:3].reshape(-1),b.bank.grad)
    torch.testing.assert_close(grad,a.bank.grad,rtol=1e-10,atol=1e-12)
    ids = a.masks()['source'][:,:3].reshape(-1)
    pos = (ids==ids[0]).nonzero().flatten()
    assert not torch.equal(b.bank.grad[pos[0]],b.bank.grad[pos[1]])
    print('identical logits, gradient sum error',float((grad-a.bank.grad).abs().max()),
          'additional weights',b.bank.numel()-a.bank.numel())


if __name__=='__main__':
    torch.set_num_threads(1)
    check()

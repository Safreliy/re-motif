"""Restrict each layer's G/U/D gradients without truncating cross-layer VJPs."""
import torch
from .compact import foreign


class OwnerVJP:
    """Capture each routed output cotangent and replay only its owner edges.

    Standard backprop remains responsible for coefficient, hidden-state,
    router and preceding-layer derivatives. Only the local matrix gradients
    are replaced, after the complete backward pass and before clipping.
    """
    def __init__(self,layers):
        self.modules=[layer.mlp.experts for layer in layers]
        self.cache={}
        self.handles=[mod.register_forward_hook(self.capture) for mod in self.modules]

    def capture(self,mod,args,out):
        if not torch.is_grad_enabled():
            return
        assert mod not in self.cache
        x,ids,p=args
        self.cache[mod]=[x.detach(),ids.detach(),p.detach()]
        out.register_hook(lambda grad:self.cache[mod].append(grad.detach()))

    def apply(self):
        for mod in self.modules:
            x,ids,p,grad=self.cache.pop(mod)
            bank=mod.bank
            c=bank.coeff.detach().masked_fill(foreign(bank),0.)
            with torch.autocast(x.device.type,dtype=torch.bfloat16):
                y=(bank.experts(x,ids,c)*p.unsqueeze(-1)).sum(1)
            mats=(bank.gate,bank.up,bank.down)
            partial=torch.autograd.grad(y,mats,grad.to(y.dtype))
            for param,g in zip(mats,partial):
                param.grad=g

    def close(self):
        for h in self.handles:
            h.remove()
        self.handles.clear()
        assert not self.cache

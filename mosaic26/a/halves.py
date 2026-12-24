"""Optional specialization v2. Expose twice as many recipe columns, same weights."""
from types import SimpleNamespace
import torch
from .policy import Specialize


class Halves(Specialize):
    def forward(self, recipe):
        diff = self.delta * self.mask
        out = torch.stack((recipe + diff, recipe - diff), dim=-1).flatten(1)
        if self.training and out.requires_grad and self.mode == 'adaptive':
            out.retain_grad()
            self.probe = out
        return out

    @torch.no_grad()
    def update(self, recipe, opt, step, total):
        if self.mode != 'adaptive':
            return super().update(recipe,opt,step,total)
        # Gradient difference is the derivative along the missing contrast.
        # Estimate only when the projected residual opposes the other consumers.
        g = self.probe.grad.float().unflatten(-1,(-1,2))
        del self.probe
        contrast = g[...,0]-g[...,1]
        return super().update(SimpleNamespace(grad=contrast),opt,step,total)

    @torch.no_grad()
    def merge(self,recipe,opt,edges):
        if (self.delta[edges & self.mask] != 0).any():
            raise ValueError('Nonzero contrasts cannot be folded into one scalar')
        super().merge(recipe,opt,edges)

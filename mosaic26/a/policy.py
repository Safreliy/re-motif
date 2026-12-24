"""Progressive personal corrections on consumer × group recipe edges."""
import torch
from torch import nn


class Specialize(nn.Module):
    def __init__(self, n=4, k=12, budget=12, mode="adaptive", seed=0):
        super().__init__()
        assert mode in ("adaptive", "static", "random", "planned", "shared")
        assert 0 < budget <= n*k
        self.mode, self.budget, self.seed = mode, budget, seed
        self.delta = nn.Parameter(torch.zeros(n,k))
        self.register_buffer("mask", torch.zeros(n,k,dtype=torch.bool))
        self.register_buffer("score", torch.zeros(n,k))
        if mode == "static":
            self.mask.flatten()[self.order()[:budget]] = True

    def order(self):
        return torch.randperm(self.mask.numel(), generator=torch.Generator().manual_seed(self.seed))

    def forward(self, recipe):
        return recipe + self.mask * self.delta

    @torch.no_grad()
    def merge(self, recipe, opt, edges):
        # Fold private value into its original edge. Preserve base Adam clock.
        edges = edges & self.mask
        recipe.add_(self.delta * edges)
        self.delta.masked_fill_(edges, 0)
        self.mask.logical_and_(~edges)
        for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
            value = opt.state.get(self.delta, {}).get(key)
            if value is not None:
                value.masked_fill_(edges, 0)

    @torch.no_grad()
    def update(self, recipe, opt, step, total):
        """After opt.step and before zero_grad, 1-based. Return JSON events."""
        if self.mode in ("static", "shared"):
            return []
        grad = recipe.grad.detach().float()
        peers = grad.sum(0) - grad
        # Opposite slopes on the common gain, weighted by local loss sensitivity.
        self.score.lerp_(torch.where(grad*peers < 0, grad.abs(), 0.), .1)
        stages = [j for j in range(1,5) if max(1,total*j//6) == step]
        if not stages:
            return []
        target = (self.budget*max(stages)+3)//4
        old = self.mask.flatten().cpu().clone()
        scores = self.score.flatten().cpu()
        if self.mode == "adaptive":
            order = scores.argsort(descending=True, stable=True)
            order = order[scores[order] > 0]
        elif self.mode == "random":
            order = self.order()
        else:
            order = torch.arange(old.numel()).view_as(self.mask).T.flatten()
        chosen = order[~old[order]][:max(0,target-int(old.sum()))]
        self.mask.flatten()[chosen.to(self.mask.device)] = True
        return [dict(step=step, target=target, added=chosen.tolist(),
                     scores=scores.tolist(), active=self.mask.flatten().nonzero().flatten().tolist())]

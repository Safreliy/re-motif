"""Discrete type assignment. The optimizer and temperature schedule are external."""

import math

import torch
from torch import nn

from .geometry import Graph


def init_weights(shape, seed, gain):
    # Var(weight) = gain²/2, compensated for incoming tiles by Graph.
    bound = math.sqrt(1.5) * gain
    return torch.empty(shape).uniform_(-bound, bound, generator=torch.Generator().manual_seed(seed))


class Mosaic(nn.Module):
    """source shares a bank across tasks. joint and fixed fit separate banks.

    transfer and split take a frozen [K,2,2] source bank. random uses one
    shared frozen initialization. split starts with four identical copies of
    the logits and subsequently addresses each of the four positions freely.
    """

    def __init__(self, geometry, width, depth, k, tasks, mode, seed,
                 bank=None, gain=1.5, norm=True):
        super().__init__()
        if mode not in ("source", "joint", "fixed", "transfer", "random", "split"):
            raise ValueError("unknown mode")
        if min(tasks, k) < 1:
            raise ValueError("expected positive tasks and k")
        self.mode = mode
        self.graph = Graph(geometry, width, depth, norm)
        if mode in ("transfer", "split"):
            if bank is None or bank.shape not in ((k, 2, 2), (1, k, 2, 2)):
                raise ValueError("supply a shared [K,2,2] bank")
            self.register_buffer("bank", bank.detach().reshape(1, k, 2, 2).clone())
        else:
            if bank is not None:
                raise ValueError("bank only valid for transfer and split")
            n = tasks if mode in ("fixed", "joint") else 1
            weights = init_weights((n, k, 2, 2), seed, gain)
            if mode == "random":
                self.register_buffer("bank", weights)
            else:
                self.bank = nn.Parameter(weights)
        rng = torch.Generator().manual_seed(seed + 1)
        logits = torch.randn(tasks, depth, self.graph.p, k, generator=rng) * 0.1
        logits = logits.to(self.bank)
        if mode == "split":
            logits = logits.unsqueeze(-2).repeat(1, 1, 1, 4, 1)
        if mode == "fixed":
            self.register_buffer("logits", logits)
        else:
            self.logits = nn.Parameter(logits)

    def indices(self):
        return self.logits.argmax(-1)

    def decode(self, indices):
        """Hard inference with no one-hot expansion or softmax."""
        if self.mode == "split":
            coord = torch.arange(4, device=indices.device)
            blocks = self.bank[0].flatten(-2)[indices, coord]
            return blocks.unflatten(-1, (2, 2))
        if self.bank.size(0) == 1:
            return self.bank[0][indices]
        task = torch.arange(indices.size(0), device=indices.device)[:, None, None]
        return self.bank[task, indices]

    def forward(self, x, tau=1., selection="ste"):
        if selection not in ("hard", "soft", "ste"):
            raise ValueError("expected hard, soft or ste")
        if selection == "hard" or self.mode == "fixed":
            return self.graph(x, self.decode(self.indices()))
        probs = (self.logits / tau).softmax(-1)
        if selection == "ste":
            hard = torch.zeros_like(probs).scatter_(-1, self.indices().unsqueeze(-1), 1.)
            probs = hard + (probs - probs.detach())
        if self.mode == "split":
            blocks = (probs * self.bank[0].flatten(-2).T).sum(-1)
        else:
            blocks = probs.flatten(1, 2) @ self.bank.flatten(-2)
        return self.graph(x, blocks.reshape(x.size(0), self.graph.depth, self.graph.p, 2, 2))

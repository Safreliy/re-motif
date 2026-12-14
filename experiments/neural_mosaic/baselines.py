"""Independent baselines trained in parallel, without biases."""

import math

import torch
from torch import nn

from .geometry import Graph
from .search import init_weights


class Free(nn.Module):
    def __init__(self, geometry, width, depth, tasks, seed, gain=1.5, norm=True):
        super().__init__()
        self.graph = Graph(geometry, width, depth, norm)
        self.weights = nn.Parameter(init_weights((tasks, depth, self.graph.p, 2, 2), seed, gain))

    def forward(self, x, tau=1., selection="ste"):
        return self.graph(x, self.weights)


class MLP(nn.Module):
    def __init__(self, width, hidden, tasks, seed):
        super().__init__()
        bound = math.sqrt(6 / (width + hidden))
        rng = torch.Generator().manual_seed(seed)
        self.w1 = nn.Parameter(torch.empty(tasks, width, hidden).uniform_(-bound, bound, generator=rng))
        self.w2 = nn.Parameter(torch.empty(tasks, hidden, width).uniform_(-bound, bound, generator=rng))

    def forward(self, x, tau=1., selection="ste"):
        return x.bmm(self.w1).tanh().bmm(self.w2).tanh()

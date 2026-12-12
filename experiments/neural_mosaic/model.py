"""Reference network tiled with shared 2-by-2 scalar neuron groups."""

from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F


class ScalarMosaic(nn.Module):
    """One row of scalar neurons per level and one tile per adjacent pair.

    Layout indices have shape [depth, width - 1]. Each tile contributes the
    four directed edges between its adjacent input and output column pairs.
    Consecutive tiles overlap in a column. If two tiles contribute to the
    same directed edge, their weights add. Every output neuron activates
    once after its incoming contributions have been reduced.
    """

    def __init__(self, width, tile_types, activation=torch.tanh, *, tied=True):
        super().__init__()
        if type(width) is not int or width < 2:
            raise ValueError("width must be an integer >= 2")
        layout = torch.as_tensor(tile_types)
        if layout.ndim != 2 or layout.shape[0] == 0 or layout.shape[1] != width - 1:
            raise ValueError("tile_types must have shape [positive depth, width - 1]")
        if layout.is_floating_point() or layout.is_complex() or layout.dtype == torch.bool:
            raise ValueError("tile_types must contain integer indices")
        layout = layout.to(device="cpu", dtype=torch.long)
        types = torch.unique(layout)
        if not torch.equal(types, torch.arange(types.numel())):
            raise ValueError("tile type indices must be contiguous starting at zero")
        self.register_buffer("tile_types", layout.clone())
        self.width = width
        self.activation = activation
        bank = torch.empty(types.numel(), 2, 2).uniform_(-0.5, 0.5)
        self.weights = nn.Parameter(bank if tied else bank[layout])

    @property
    def tied(self):
        return self.weights.ndim == 3

    def untied(self):
        """Copy the current model, giving each placement independent weights."""
        result = deepcopy(self)
        if self.tied:
            result.weights = nn.Parameter(
                self.weights.detach()[self.tile_types],
                requires_grad=self.weights.requires_grad,
            )
        return result

    def forward(self, x):
        if x.ndim < 1 or x.shape[-1] != self.width:
            raise ValueError(f"expected last dimension of width {self.width}")
        # Keep each layer's effective graph banded. The two shifted vectors
        # accumulate overlapping tiles without introducing any extra weights.
        weights = self.weights[self.tile_types] if self.tied else self.weights
        for row in weights.unbind():
            inputs = x.unfold(-1, 2, 1)
            contributions = torch.einsum("...ti,toi->...to", inputs, row)
            preactivation = F.pad(contributions[..., 0], (0, 1)) + F.pad(contributions[..., 1], (1, 0))
            x = self.activation(preactivation)
        return x

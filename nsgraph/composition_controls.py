"""Fully connected control for the composition task."""
from math import isqrt

from torch import nn


class DenseControl(nn.Module):
    """Two equal hidden layers, nearest total parameter count including biases."""

    def __init__(self, input_dim: int, output_dim: int, target_params: int):
        super().__init__()
        if min(input_dim, output_dim, target_params) < 1:
            raise ValueError("Dimensions and target_params must be positive")
        # Total weights and biases = h² + b*h + output_dim
        b = input_dim + output_dim + 2
        lower = max(1, (isqrt(b*b + 4*(target_params - output_dim)) - b) // 2)
        h = min((lower, lower + 1),
                key=lambda n: abs(n*n + b*n + output_dim - target_params))
        self.hidden_dim = h
        self.layers = nn.Sequential(
            nn.Linear(input_dim, h), nn.GELU(),
            nn.Linear(h, h), nn.GELU(),
            nn.Linear(h, output_dim),
        )

    def macs(self) -> int:
        """Forward matrix multiply-accumulates for one example."""
        return sum(layer.weight.numel() for layer in self.layers if isinstance(layer, nn.Linear))

    def forward(self, x):
        return self.layers(x)

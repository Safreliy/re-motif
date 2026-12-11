"""Small matched controls for the external feature-space pilot."""

import random

import torch
from torch import nn
from torch.nn import functional as F

from nsgraph.model import ENCODER, ModelConfig, Occurrence, Placement, SubgraphLibrary

VARIANTS = ("coherent", "independent", "closed", "untied", "compact", "head", "prototype")
PORT_WIDTH = 4
HIDDEN = 32


def placement(graph_id, *, closed=False):
    rng = random.Random(graph_id)
    order = rng.sample(range(4), 4)
    omitted_intermediates = rng.randrange(3)
    phases = [(0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 0)]
    occurrences = [None] * 4
    incoming = {}
    for depth, index in enumerate(order):
        occurrences[index] = Occurrence(index // 2, depth * 3, index, phases[index])
        predecessor = order[depth - 1] if depth else None
        incoming[index, 0] = (ENCODER if depth == 0 else (predecessor, 2),)
        if not closed:
            use_intermediate = depth and depth - 1 != omitted_intermediates
            for phase in (1, 2):
                incoming[index, phase] = ((predecessor, phase - 1) if use_intermediate else ENCODER,)
    return Placement(tuple(occurrences), incoming, ((order[-1], 2),))


class Compact(nn.Module):
    """Dense control with one 32×80 adaptable matrix and a learned initialization."""

    def __init__(self, input_dim, output_dim, *, adaptable_width=80, hidden_width=26, readout_width=4):
        super().__init__()
        self.encoder = nn.Linear(input_dim, PORT_WIDTH)
        self.input_layer = nn.Linear(PORT_WIDTH, 32)
        self.adaptable_layer = nn.Linear(32, adaptable_width)
        self.output_layer = nn.Linear(adaptable_width, hidden_width)
        self.project = nn.Linear(hidden_width, readout_width)
        self.head = nn.Linear(readout_width, output_dim)

    def initial_boundary(self, _):
        return {"weight": self.adaptable_layer.weight.clone()}

    def forward(self, x, _, boundary):
        x = F.silu(self.input_layer(self.encoder(x)))
        x = F.silu(F.linear(x, boundary["weight"], self.adaptable_layer.bias))
        return self.head(self.project(F.silu(self.output_layer(x))))

    def counts(self):
        return sum(layer.weight.numel() for layer in self.children())


class Head(nn.Module):
    """Linear classifier that adapts its weight and bias on the shared features."""

    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.linear = nn.Linear(input_dim, output_dim)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def initial_boundary(self, _):
        return {"weight": self.linear.weight.clone(), "bias": self.linear.bias.clone()}

    def forward(self, x, _, boundary):
        return F.linear(x, boundary["weight"], boundary["bias"])

    def counts(self):
        return self.linear.in_features * self.linear.out_features


def make_model(variant, input_dim, output_dim):
    if variant == "compact":
        return Compact(input_dim, output_dim)
    if variant == "head":
        return Head(input_dim, output_dim)
    return SubgraphLibrary(ModelConfig(
        input_dim=input_dim, output_dim=output_dim, num_types=2, num_occurrences=4,
        q=3, m=HIDDEN, p=PORT_WIDTH, max_fanin=1,
        sharing="coherent" if variant == "closed" else variant,
        ports="closed" if variant == "closed" else "open",
    ))


def accounting(model, graph):
    if isinstance(model, SubgraphLibrary):
        return model.parameter_counts(graph)
    return {
        "prior_total": sum(parameter.numel() for parameter in model.parameters()),
        "adaptation": sum(parameter.numel() for parameter in model.initial_boundary(graph).values()),
        "affine_macs_per_example": model.counts(),
    }

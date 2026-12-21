"""Use the independently exercised NVRTC matvec for existing routed expert groups."""
from contextlib import contextmanager, ExitStack
from unittest.mock import patch
import torch
from torch.nn import functional as F
from .fast_route import install as install_fast_route


class GroupFusion:
    def __init__(self, group, matvec):
        self.group = group
        self.original = group.evaluate
        self.matvec = matvec

    def __call__(self, idx, inputs):
        if inputs.ndim != 3 or inputs.size(1) != 1:
            return self.original(idx, inputs)
        g = self.group.g[idx]
        gs = self.group.gs[idx]
        d = self.group.d[idx]
        ds = self.group.ds[idx]
        vector = inputs[:, 0]
        intermediates = []
        for packed, factors, value in zip(g.unbind(), gs.unbind(), vector.unbind(), strict=True):
            gu = self.matvec(packed, factors, value.contiguous(), self.group.bits)
            gate, up = gu.chunk(2)
            intermediates.append(F.silu(gate) * up)
        output = [self.matvec(packed, factors, value, self.group.bits) for packed, factors, value in
                  zip(d.unbind(), ds.unbind(), intermediates, strict=True)]
        return torch.stack(output).unsqueeze(1)


@contextmanager
def install(model, matvec, *, fast_route=False):
    """Apply fusion on resident groups only and restore the original graph on exit."""
    with ExitStack() as stack:
        for layer in model.layers:
            experts = layer.mlp.experts
            dp = experts.dp if hasattr(experts, "dp") else experts
            if not hasattr(dp, "groups"):
                raise ValueError("Unexpected routed expert module")
            for group in dp.groups:
                stack.enter_context(patch.object(group, "evaluate", GroupFusion(group, matvec)))
        if fast_route:
            stack.enter_context(install_fast_route(model))
        yield

"""Small checks for interlayer ownership, distinct inputs and strict reload."""
import copy
import io
import json

import torch
from torch import nn
from torch.nn import functional as F

from .bank import MODES, install


class Probe(nn.Module):
    def __init__(self, width, layers, mode):
        super().__init__()
        self.blocks = nn.ModuleList(nn.Module() for _ in range(layers))
        for block in self.blocks:
            block.ff = nn.Module()
            block.ff.node = nn.Linear(width, width, bias=False)
        install(self, mode)


def delta(left, right):
    return float((left.detach() - right.detach()).abs().max())


def check(width, layers, mode):
    torch.manual_seed(26)
    model = Probe(width, layers, mode).double()
    a, b = [block.ff.node for block in model.blocks[:2]]
    x, y = [torch.randn(3, width, dtype=torch.float64) for _ in range(2)]
    shared = mode.startswith("shared")
    assert (a.matrices()[0] is b.matrices()[0]) == shared
    assert (a.matrices()[-1] is not b.matrices()[-1])
    z1, z2 = a(x), b(y)
    assert not torch.equal(z1, z2)
    torch.testing.assert_close(z1, F.linear(x, a.projection_weight()))
    torch.testing.assert_close(z2, F.linear(y, b.projection_weight()))
    if shared:
        torch.testing.assert_close(a(x)[..., :len(a.matrices()[0])],
                                   b(x)[..., :len(a.matrices()[0])])
        common = a.matrices()[0]
        ga = torch.autograd.grad(z1.square().sum(), common, retain_graph=True)[0]
        gb = torch.autograd.grad(z2.square().sum(), common, retain_graph=True)[0]
        both = torch.autograd.grad(z1.square().sum() + z2.square().sum(),
                                   common, retain_graph=True)[0]
        assert ga.norm().item() > 0 and gb.norm().item() > 0
        torch.testing.assert_close(both, ga + gb)
        assert delta(z1, a(x, disable=("global",))) > 0
        assert delta(z1, a(x, disable=("stage",))) > 0
    assert delta(z1, a(x, disable=("local",))) > 0

    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    for _ in range(3):
        optimizer.zero_grad(set_to_none=True)
        loss = a(x).square().mean() + b(y).square().mean()
        loss.backward()
        optimizer.step()

    stream = io.BytesIO()
    torch.save(model.state_dict(), stream)
    stream.seek(0)
    reload = Probe(width, layers, mode).double()
    reload.load_state_dict(torch.load(stream, weights_only=True), strict=True)
    copied = copy.deepcopy(model)
    if shared:
        assert copied.blocks[0].ff.node.matrices()[0] is copied.interlayer_bank.global_rows
        assert copied.interlayer_bank.global_rows is not model.interlayer_bank.global_rows
    reloaded_node = reload.blocks[0].ff.node
    logits = a(x)
    torch.testing.assert_close(reloaded_node(x), logits, atol=0, rtol=0)
    alignment_delta = delta(reloaded_node(x), reloaded_node(x, disable=("alignment",)))
    assert (alignment_delta > 0) == mode.endswith("_aligned")
    return {
        "width": width,
        "layers": layers,
        "mode": mode,
        "parameters": sum(p.numel() for p in model.parameters()),
        "alignment_delta": alignment_delta,
        "reload_delta": delta(reloaded_node(x), logits),
        "first_two_consumers": [a.parameter_ids(), b.parameter_ids()],
    }


if __name__ == "__main__":
    torch.set_num_threads(2)
    for width, layers in ((40, 2), (160, 10)):
        for mode in MODES:
            print(json.dumps(check(width, layers, mode)))

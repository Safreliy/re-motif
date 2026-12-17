"""Reconstruct the FFN routes of XV compact, seed 150701, after step 512.

CPU demonstration with random weights. Attention and the residual stream are
omitted. Each layer gets its own input u after the outer normalization.
"""
import torch
import torch.nn.functional as F
from torch import nn

D = 256
WIDTHS = (192, 144, 192, 192, 192, 96, 192, 192, 144)
ROUTES = (
    ((8,), (2, 3)), ((4,), (6, 7)), ((1,), (2, 3)),
    ((5,), (6, 7)), ((0,), (2, 3)), ((4,), (6, 7)),
)


class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.gate = nn.Linear(D, width, bias=False)
        self.value = nn.Linear(D, width, bias=False)
        self.down = nn.Linear(width, D, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.value(x))


def stage(blocks, x, packed):
    if not packed:
        return sum(block(x) for block in blocks)
    # Stack the input projections vertically and the output projections
    # horizontally. This only works for blocks sharing the same input.
    up = torch.cat([proj.weight for attr in ("gate", "value")
                    for proj in (getattr(b, attr) for b in blocks)])
    down = torch.cat([b.down.weight for b in blocks], dim=1)
    gate, value = F.linear(x, up).chunk(2, dim=-1)
    return F.linear(F.silu(gate) * value, down)


def ffn(bank, u, route, packed=False):
    first, second = route
    z = u + stage([bank[i] for i in first], u, packed)
    v = F.rms_norm(z, (D,), eps=1e-6)
    return stage([bank[i] for i in second], v, packed)


def main():
    torch.manual_seed(150701)
    torch.set_num_threads(1)
    bank = nn.ModuleList(Block(w) for w in WIDTHS).double()
    inputs = torch.randn(len(ROUTES), 4, D, dtype=torch.float64)
    calls = [i for row in ROUTES for ids in row for i in ids]
    count = sum(p.numel() for p in bank.parameters())
    active = sum(WIDTHS[i] for i in calls)
    assert (count, len(calls), active) == (1_179_648, 18, 3264)

    def run(packed):
        return torch.stack([ffn(bank, x, row, packed) for x, row in zip(inputs, ROUTES)])

    explicit, packed = run(False), run(True)
    torch.testing.assert_close(explicit, packed)
    losses = explicit.square().mean(dim=(1, 2))
    # The same second-stage block 2 contributes in layers 1, 3 and 5.
    weight = bank[2].down.weight
    parts = [torch.autograd.grad(losses[i], weight, retain_graph=True)[0] for i in (0, 2, 4)]
    losses.sum().backward()
    torch.testing.assert_close(weight.grad, sum(parts))
    grads = [p.grad.clone() for p in bank.parameters()]
    bank.zero_grad(set_to_none=True)
    packed.square().mean(dim=(1, 2)).sum().backward()
    for param, ref in zip(bank.parameters(), grads):
        torch.testing.assert_close(param.grad, ref)
    print(f"FFN: {len(bank)} blocks, {len(calls)} calls, {count:,} parameters, "
          f"{6*D*active:,} matrix FLOP/token")
    print("OK: shared gradients, packed outputs and packed gradients")


if __name__ == "__main__":
    main()

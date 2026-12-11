"""Independent check of the 4x6 field against an explicitly wired reference."""
from copy import deepcopy
import json

import torch
from tile_graph import TileGraph


def check():
    torch.manual_seed(9623)
    torch.set_num_threads(1)
    model = TileGraph.example(5).double()
    x = torch.randn(7, 6, 5, dtype=torch.double, requires_grad=True)
    target = torch.randn_like(x)
    a, b = model.tiles["A"], model.tiles["B"]
    calls = []
    hook = a.register_forward_hook(
        lambda m, inputs, out: calls.append((tuple(map(id, m.parameters())), out)))
    y = model(x)
    hook.remove()
    ids = tuple(map(id, a.parameters()))
    assert len(calls) == 4 and all(c[0] == ids for c in calls)
    assert len({c[1].untyped_storage().data_ptr() for c in calls}) == 4
    loss = (y - target).square().mean()
    loss.backward()
    # No use of the graph's routes, trace, untied() or placement metadata here.
    units = [deepcopy(a) for _ in range(4)]
    wide = deepcopy(b)
    for unit in [*units, wide]:
        unit.zero_grad()
    z = x.detach().clone().requires_grad_()
    first = [unit(chunk) for unit, chunk in zip(units[:3], z.chunk(3, 1))]
    ref = torch.cat([wide(torch.cat(first[:2], 1)), units[3](first[2])], 1)
    torch.testing.assert_close(y, ref, rtol=0, atol=0)
    (ref - target).square().mean().backward()
    torch.testing.assert_close(x.grad, z.grad)
    for p, q in zip(b.parameters(), wide.parameters()):
        torch.testing.assert_close(p.grad, q.grad)

    def grad(m):
        return torch.cat([p.grad.flatten() for p in m.parameters()])

    terms = torch.stack(list(map(grad, units)))
    norms = terms.norm(dim=1)
    assert norms.min() > 1e-8
    torch.testing.assert_close(grad(a), terms.sum(0), atol=1e-13, rtol=1e-12)
    return dict(seed=9623, torch=torch.__version__, graph=model.describe(),
                A_parameter_ids_equal=True, A_distinct_storage=4,
                A_grad_norms=norms.tolist(), A_total_grad_norm=grad(a).norm().item(),
                A_grad_max_abs_error=(grad(a)-terms.sum(0)).abs().max().item(),
                B_grad_max_abs_error=(grad(b)-grad(wide)).abs().max().item(),
                x_grad_max_abs_error=(x.grad-z.grad).abs().max().item(),
                output_max_abs_error=(ref-y).abs().max().item())


if __name__ == "__main__":
    print(json.dumps(check(), indent=2))

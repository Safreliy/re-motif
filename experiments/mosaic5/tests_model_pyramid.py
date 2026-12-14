"""Two resolutions, tied gradients, strict isolation, and scalar-oracle agreement."""
import copy
import json

import torch

from growth import mutate
from model import BASE, Mosaic
from model_controls import free
from reference import reference


class Probe(Mosaic):
    def _mix(self, stencil):
        self.stencil = stencil
        return super()._mix(stencil)


def check(spatial, tasks):
    cfg = dict(width=12, growth=True, tasks=tasks, spatial=spatial, pyramid=True)
    m = Probe(**cfg).double().eval()
    m.set_defs([mutate(3, 2, 2, 2), mutate(BASE, 7, 3, 1)])
    with torch.no_grad():
        m.routes.normal_()
        ids = m.routes[..., :19].argmax(-1).view(tasks, 6, -1)
        shared = sorted(set(ids[:, :2].flatten().tolist()) & set(ids[:, 2:].flatten().tolist()))
        assert BASE in shared and BASE + 2 in shared
    x = torch.randn(tasks, 2, 3, 32, 32, dtype=torch.float64).squeeze(0).requires_grad_()
    output, trace = m(x, trace=True)
    assert [v.shape[-1] for v in trace.values()] == [16, 16, 16, 8, 8, 8, 8, 8, 2]
    oracle = reference(m, x)
    objective = torch.randn_like(output)
    params = [x, *m.bank.parameters(), *m.head.parameters()]
    grads = torch.autograd.grad((output * objective).sum(), params + [m.stencil], retain_graph=True)
    truth = torch.autograd.grad((oracle * objective).sum(), params)
    diff = max((a - b).abs().max().item() for a, b in zip(grads, truth))
    assert diff < 1e-10 and (output - oracle).abs().max() < 1e-10
    contributions = []
    for start, end in ((0, 2), (2, 6)):
        partial = torch.zeros_like(grads[-1])
        partial[..., start:end, :, :, :] = grads[-1][..., start:end, :, :, :]
        contributions.append(torch.autograd.grad(m.stencil, m.bank.taps, partial, retain_graph=True)[0])
    total = torch.autograd.grad((output * objective).sum(), m.bank.taps, retain_graph=True)[0]
    tied_err = (sum(contributions) - total).abs().max().item()
    assert tied_err < 1e-10
    assert all(z[3].norm() > 0 for z in contributions)
    node = trace["level5"][..., 4, 4].sum()
    dx = torch.autograd.grad(node, x)[0]
    influenced = (dx.reshape(-1, 3, 8, 4, 8, 4).abs().sum((0, 1, 3, 5)) > 0).sum().item()
    if spatial:
        assert influenced == 64
    else:
        assert influenced == 1
    # Swap two full 4x4 tiles in one quadrant, keeping internal orientation.
    with torch.no_grad():
        altered = x.clone()
        altered[..., :4, :4] = x[..., :4, 4:8]
        altered[..., :4, 4:8] = x[..., :4, :4]
        change = (output - m(altered)).abs().max().item()
        assert (change > 1e-10) == spatial
        single = Mosaic(**cfg).double()
        single.load_state_dict(m.state_dict())
        single.set_map(m.hard_map())
        assert torch.equal(single.eval()(x), output)
        task = single.transfer(5).eval()
        images = x if tasks == 1 else x[0]
        untied = free(copy.deepcopy(task)).eval()
        torch.testing.assert_close(untied(images), task(images))
    return dict(tasks=tasks, spatial=spatial, logit_error=(output - oracle).detach().abs().max().item(),
                grad_error=diff, tied_error=tied_err, common_ids=shared,
                gradient_row3_norm=[v[3].norm().item() for v in contributions],
                influenced=influenced, within_change=change)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.manual_seed(65)
    print(json.dumps([check(s, t) for s in (True, False) for t in (1, 3)]))

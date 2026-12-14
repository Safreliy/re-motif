"""Numerical checks for first-order scoring of source placements."""
import copy

import torch
from torch.nn import functional as F

from growth import grow, mutate
from growth_placement import derivatives
from model import Mosaic


class Perturbed(Mosaic):
    def _mix(self, stencil):
        return super()._mix(stencil + self.perturbation)


def test():
    torch.set_num_threads(1)
    torch.manual_seed(3305)
    m = Mosaic(tasks=3, width=8, growth=True).double().eval()
    m.set_defs([mutate(1, 2, 6, 2)])
    x = torch.randn(3, 6, 3, 32, 32, dtype=torch.double)
    y = torch.randint(5, (3, 6))
    grad = derivatives(m, x, y)
    p = copy.deepcopy(m)
    p.__class__ = Perturbed
    direction = torch.randn_like(grad)
    def loss(h):
        p.perturbation = h * direction
        return float(F.cross_entropy(p(x).flatten(0, 1), y.flatten()).detach())
    err = abs((loss(1e-5) - loss(-1e-5)) / 2e-5 - (grad * direction).sum().item())
    assert err < 1e-7
    print("finite_difference_error", err)
    xh, yh = x.roll(1, 1), y
    before = copy.deepcopy(m.state_dict())
    rng = torch.get_rng_state()
    logs = []
    for mode in ("all", "gradient", "random", "shared_gradient"):
        log = grow(m, xh, yh, 2, guide=(x, y), placement=mode, independent=True, audit=False)
        assert torch.equal(torch.get_rng_state(), rng)
        assert all(torch.equal(value, m.state_dict()[k]) for k, value in before.items())
        assert m.defs == [mutate(1, 2, 6, 2)]
        assert not log["accepted"]
        logs.append(log)
    for full, guided, rnd, shared in zip(*(log["trials"] for log in logs)):
        assert full["defs"] == guided["defs"] == rnd["defs"] == shared["defs"]
        assert guided["replacements"] == rnd["replacements"] == shared["replacements"]
        assert guided["replacements"] == (full["replacements"] + 3) // 4
        assert guided["predicted"] >= rnd["predicted"] - 1e-12
        assert guided["predicted"] >= shared["predicted"] - 1e-12
        # At initialization every task has exactly the same eligible sites.
        slots = m.routes[0, ..., 0].numel()
        multiplicities = torch.bincount(torch.tensor(shared["locations"], dtype=torch.long) % slots)
        assert int(((multiplicities > 0) & (multiplicities < m.tasks)).sum()) <= 1
    print("placements", len(logs[0]["trials"]), "matched")


if __name__ == "__main__":
    test()

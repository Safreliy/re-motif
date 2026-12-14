import copy

import torch

from model import Mosaic
from model_search import restrict, displacement, probe, stats
from growth import mutate


def test():
    torch.set_num_threads(1)
    torch.manual_seed(122)
    m = Mosaic(growth=True, width=16, tasks=3)
    m.set_defs([mutate(1, 2, 3, 2), mutate(16, 12, 4, 1)])
    m = m.transfer(5)
    spec = m.hard_map()
    assert stats(m, spec)["choices"] == 19
    assert stats(copy.deepcopy(m).requires_grad_(False), spec)["choices"] == 1
    x = torch.randn(8, 3, 32, 32)
    for kind in ("near", "random"):
        rng = torch.get_rng_state()
        a = restrict(copy.deepcopy(m), kind, 31)
        assert torch.equal(torch.get_rng_state(), rng)
        s = stats(a, spec)
        assert s["choices"] == 4
        perturbed = probe(copy.deepcopy(a), 2)
        assert stats(perturbed, spec) == s
        assert torch.equal(torch.get_rng_state(), rng)
        assert 0 < (perturbed.bank.mix - a.bank.mix).abs().max() < 1.1e-6
        assert a.hard_map() == spec
        assert torch.equal(m(x), a(x))
        assert max(displacement(a, spec)) == 0.
        enabled = a.routes > -100
        assert torch.all(enabled.sum(-1) == 4)
        opt = torch.optim.AdamW([a.routes], lr=.04)
        for _ in range(45):
            opt.zero_grad()
            a(x).square().sum().backward()
            assert torch.all(a.routes.grad[~enabled] == 0)
            opt.step()
        assert torch.all(enabled.gather(-1, a.routes.argmax(-1, keepdim=True)))
        assert stats(a, spec)["reachable_ports"] == s["reachable_ports"]
        assert max(displacement(a, spec)) > 0.
        restored = copy.deepcopy(m).set_map(a.hard_map())
        assert torch.equal(restored(x), a(x))
        print(kind, displacement(a, spec))


if __name__ == "__main__":
    test()

import copy
import torch

from growth import mutate
from model import Mosaic, BASE, PORTS
from model_controls import discrete, free, randomize


def test():
    torch.set_num_threads(1)
    torch.manual_seed(501)
    x, y = torch.randn(8, 3, 32, 32), torch.randint(5, (8,))
    for spatial in (True, False):
        config = dict(classes=5, growth=True, width=16, spatial=spatial)
        m = Mosaic(**config)
        m.set_defs([mutate(3, 9, 5, 2), mutate(BASE, BASE + 1, 3, 1)])
        with torch.no_grad():
            m.routes.normal_()
        m = m.transfer(5).eval()
        a = discrete(copy.deepcopy(m), x, y, 1, 8, batch=8)
        generator = torch.Generator().manual_seed(1)
        schedule = torch.stack([torch.randint(len(x), (8,), generator=generator) for _ in range(8)])
        replay = discrete(copy.deepcopy(m), x, y, 99, 8, batch=8, schedule=schedule)
        assert torch.equal(a.routes, replay.routes)
        full = torch.arange(8).repeat(8, 1)
        ordered = discrete(copy.deepcopy(m), x, y, 1, 8, batch=8, schedule=full)
        assert torch.equal(m.head.weight, ordered.head.weight)
        for key, value in m.state_dict().items():
            if key != "routes":
                assert torch.equal(a.state_dict()[key], value)
        assert torch.equal(a.routes.sum(-1), torch.ones_like(a.routes[..., 0]))
        assert set(a.routes.unique().tolist()) == {0., 1.}
        assert not torch.equal(a.routes, m.routes)
        b = randomize(copy.deepcopy(m), seed=1)
        for i, ports in enumerate(PORTS):
            assert torch.equal(m.bank.taps[i, list(ports)].sort().values,
                               b.bank.taps[i, list(ports)].sort().values)
        c = free(copy.deepcopy(m)).eval()
        err = (m(x) - c(x)).abs().max()
        assert err < 1e-5
        c(x).sum().backward()
        assert c.bank.leaf.grad.norm() > 0
        d = free(Mosaic(**config).set_map(c.hard_map()), scratch=True)
        d.load_state_dict(c.state_dict())
        assert torch.equal(c(x), d.eval()(x))
        print(dict(spatial=spatial, free_error=err.item(), free_weights=c.bank.leaf.numel(),
                   discrete_edits=(m.routes != a.routes).sum().item() // 2))


if __name__ == "__main__":
    test()

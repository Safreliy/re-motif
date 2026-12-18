"""Small CPU smoke for routing, fitting, and an exactly shared channel group."""
import torch
from torch.nn import functional as F
from .pilot import experiment, fit_readout


def main():
    torch.manual_seed(1)
    experts, width, hidden = 4, 16, 24
    weights = tuple((torch.randn(shape) * .1).bfloat16() for shape in (
        (experts, width * 2, hidden), (experts, width * 2, hidden),
        (experts, hidden, width * 2),
    ))
    g, u, d = weights
    g[1, :width], u[1, :width] = g[0, :width], u[0, :width]

    def capture(split):
        x = torch.randn(96, hidden).bfloat16()
        ids = torch.arange(experts).repeat(len(x), 1)
        p = torch.softmax(torch.randn(len(x), experts), -1)
        y = torch.stack([
            F.linear(F.silu(F.linear(x, g[i])) * F.linear(x, u[i]), d[i])
            for i in range(experts)
        ], dim=1)
        return {"x": x, "ids": ids, "p": p, "y": y,
                "doc": [str(split * 100 + t // 24) for t in range(len(x))]}

    result = experiment(capture(0), {"dev": capture(1)}, weights,
                        width, pool=4, slots=2, seed=1901, ridge=.2)
    for name, value in result.items():
        assert value["bytes"] == sum(value["payload"].values()), name
        assert value["metrics"]["dev"]["ridge"]["expert_nmse"] >= 0, name
    shared = result["shared"]["metrics"]["dev"]["ridge"]
    assert shared["mean_unique_groups"] < shared["mean_naive_groups"]
    assert result["private_matched"]["bytes"] <= result["shared"]["bytes"]
    h = torch.randn(128, 8)
    want = torch.randn(3, 8)
    learned = fit_readout(h, h @ want.T, torch.ones(len(h)), torch.zeros_like(want), 1e-6)
    assert torch.allclose(learned.float(), want, atol=.008)


if __name__ == "__main__":
    main()

import copy

import torch
from torch.nn import functional as F

from model import Mosaic
from model_window import RouteWindow


def test():
    torch.set_num_threads(1)
    torch.manual_seed(1459)
    start = Mosaic(width=12).transfer(5)
    x = torch.randn(20, 3, 32, 32)
    y = torch.randint(5, (20,))
    outputs = {}
    for mode in ("none", "observe", "last", "modal"):
        m = copy.deepcopy(start)
        opt = torch.optim.AdamW(m.parameters(), lr=.075)
        window = RouteWindow(m, mode, 6, 20) if mode != "none" else None
        saved = []
        for step in range(1, 31):
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(m(x), y).backward()
            opt.step()
            if 6 <= step <= 20:
                saved.append(m.routes[..., :16].argmax(-1))
            if window:
                window.after(m, step)
        if window:
            report = window.report(m)
            assert torch.equal(torch.stack(saved), window.history)
            assert report["modal_disagreement"] > 0
            print(mode, report["modal_disagreement"], report["end_disagreement"])
        outputs[mode] = m(x).detach()
    assert torch.equal(outputs["none"], outputs["observe"])
    assert not torch.equal(outputs["last"], outputs["modal"])
    m = copy.deepcopy(start)
    vote = RouteWindow(m, "modal", 1, 4)
    for step, choice in enumerate([3, 1, 1, 3], 1):
        with torch.no_grad():
            m.routes.zero_()[..., choice] = 1
        vote.after(m, step)
    assert torch.all(vote.modal == 3)


if __name__ == "__main__":
    test()

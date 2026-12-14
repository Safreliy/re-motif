"""CPU initialization diagnostics. Uses source inputs only. No selection."""

import csv
import itertools
import sys

import torch

from .search import Mosaic
from .tasks import data


def probe(x, y, geometry, k, seed, norm, gain):
    m = Mosaic(geometry, x.size(-1), 4, k, x.size(0), "source", seed,
               gain=gain, norm=norm)
    inp = x.detach().requires_grad_()
    pred = m(inp, tau=1., selection="ste")
    loss = ((pred - y).square().sum((1, 2)) / y.square().sum((1, 2))).mean()
    dx, dout, db, dz = torch.autograd.grad(loss, (inp, pred, m.bank, m.logits))
    rms = dz.square().mean((0, 2, 3)).sqrt()
    return dict(geometry=geometry, k=k, seed=seed, norm=int(norm), gain=gain,
                nmse=loss.item(), input_over_output_grad=(dx.norm()/dout.norm()).item(),
                bank_grad_norm=db.norm().item(), output_rms=pred.detach().square().mean().sqrt().item(),
                saturated=(pred.abs() > .99).float().mean().item(),
                **{f"logit_grad_rms_{i}": v.item() for i, v in enumerate(rms)})


def main():
    torch.set_num_threads(1)
    x, y, _, _ = data("source", width=16, seed=0, n=32)
    stream = None
    for args in itertools.product("ABC", (4, 16), range(8), (False, True), (0.5, 1., 1.5, 2.)):
        row = probe(torch.from_numpy(x), torch.from_numpy(y), *args)
        if stream is None:
            stream = csv.DictWriter(sys.stdout, fieldnames=row, lineterminator="\n")
            stream.writeheader()
        stream.writerow(row)


if __name__ == "__main__":
    main()

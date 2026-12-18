"""Validate dense4 against a direct calculation without nibble packing."""
import csv
from pathlib import Path

import torch
from .packed import Packed


def reference(x):
    w = x.float().unflatten(-1, (-1, 128))
    step = w.abs().amax(-1, keepdim=True) / 7.5
    for _ in range(2):
        levels = ((w / step.clamp_min(1e-24)).floor() + .5).clamp(-7.5, 7.5)
        step = (w * levels).sum(-1, keepdim=True) / levels.square().sum(-1, keepdim=True)
    step = step.bfloat16().float()
    levels = ((w / step.clamp_min(1e-24)).floor() + .5).clamp(-7.5, 7.5)
    return (levels * step).bfloat16().flatten(-2)


@torch.no_grad()
def verify(sample, embed=False):
    module = Packed(sample, 4, device=sample.device, embed=embed)
    idx = torch.arange(len(sample), device=sample.device).flip(0)
    actual = module(idx) if embed else module.rows(idx)
    torch.testing.assert_close(actual, reference(sample)[idx], rtol=0, atol=0)
    return actual.numel()


if __name__ == '__main__':
    torch.manual_seed(1901)
    with Path(__file__).with_name('dense4.csv').open() as f:
        rows = list(csv.DictReader(f))
    assert len(set(r['key'] for r in rows)) == len(rows) == 426
    assert sum(int(r['packed_bytes']) for r in rows) == 2796027904 * 66 // 128
    n = 0
    for row in rows:
        sample = torch.randn(3, int(row['cols'])).bfloat16()
        sample[0, :128] = 0
        n += verify(sample, row['key'].endswith('embed_tokens.weight'))
    print('Synthetic CPU sample values checked:', n)

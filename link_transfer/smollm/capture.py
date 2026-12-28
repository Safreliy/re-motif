"""Collect only open Q5-fit activations. The cache stays outside the project."""
import sys
from pathlib import Path

import torch

import q5_common as q

LAYERS = (6, 14, 23)


@torch.no_grad()
def capture(folder):
    ctx = q.load_context(model=folder/'model.safetensors', config=folder/'config.json',
                         inputs=folder, seed=528, allowed=('fit',))
    rows, indices = ctx.sample('fit', 112, seed=76137)
    assert len(set(indices)) == 112
    traces = {layer: [] for layer in LAYERS}

    def save(site, x):
        layer, part = site.split('.')
        if part == 'gate' and int(layer) in traces:
            traces[int(layer)].append(x[:, 16:48].clone())

    for batch in rows[:, :48].split(4):
        ctx.hidden(batch, {}, capture=save)
    for layer in LAYERS:
        weights = {part: ctx.w[f'{layer}.{part}'].clone() for part in ('gate', 'up', 'down')}
        torch.save(dict(x=torch.cat(traces[layer]), **weights), folder/f'layer{layer}.pt')
    print('Captured 112 disjoint open documents, 32 tokens each, layers', LAYERS)


if __name__ == '__main__':
    capture(Path(sys.argv[1]))

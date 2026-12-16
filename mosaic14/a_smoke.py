"""Run the trainer and checkpoint round trip on synthetic data for all branches.

Run as python a_smoke.py from the assembled mosaic14. No experiment data is read.
"""
import contextlib
import io
import json
import tempfile
from pathlib import Path

import numpy as np
import torch

import train
from a_configs import config, MODELS


def dataset(root):
    (root / 'data.json').write_text('{"vocab":128}', encoding='utf8')
    rng = np.random.default_rng(17)
    for name, n in [('train',2000), ('dev',42)]:
        rng.integers(128, size=n, dtype='<u2').tofile(root / (name+'.bin'))
        np.array([0,n//2,n], dtype='<i8').tofile(root / (name+'.idx'))


def cases():
    yield from ((k, config(k)) for k in MODELS)
    for name in ('c_fixed', 'c_slow', 'evo_unchanged', 'evo_loss', 'evo_gradient', 'evo_random'):
        yield name, train.read(Path(__file__).parent / 'configs' / (name+'.json'))
    cfg = config('hier_both')
    cfg['model'] = dict(cfg['model'], kind='hetero')
    yield 'hetero', cfg


def exercise(root, name, cfg):
    cfg.update(device='cpu', steps=8, batch=2, save=True)
    cfg['model'] = dict(cfg['model'], d=32, vocab=128, hidden=cfg['model'].get('hidden',768)//8, seq=16)
    out = root / name
    with contextlib.redirect_stdout(io.StringIO()):
        train.run(cfg, root, out)
    raw = list(map(json.loads, (out / 'metrics.jsonl').read_text().splitlines()))
    dev = [r for r in raw if r['event']=='dev'][-1]
    assert raw[-1]['event']=='end' and dev['n_tokens']==40 and dev['tokens']==256
    ck = torch.load(out / 'last.pt', map_location='cpu', weights_only=False)
    m = train.Model(train.Config(**cfg['model'], seed=cfg['seed']))
    m.load_state_dict(ck['model'])
    restored = train.evaluate(m, root, 'dev', 2, 16, 'cpu', False)
    assert restored['nll_sum']==dev['nll_sum'], name
    assert restored['docs']==dev['docs'], name
    print(name, 'ok')


if __name__ == '__main__':
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        dataset(root)
        for name, cfg in cases():
            exercise(root, name, cfg)

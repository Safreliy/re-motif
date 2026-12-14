"""Independent cross-check of each compact export, including its input and target."""

import json
from pathlib import Path

import numpy as np

from .replay import check, cost, forward
from . import filters, tasks


def verify(folder):
    errors = {}
    for path in sorted(folder.glob('*_mini.json')):
        m = json.loads(path.read_text())
        cfg = path.with_name(path.name.replace('_mini.json', '.json'))
        full = json.loads(cfg.read_text())
        for key in ('geometry', 'width', 'depth', 'seed', 'k', 'n', 'split', 'norm', 'method'):
            if m[key] != full[key]:
                raise ValueError(f'{cfg.name}: {key}')
        p, e = m['program'], m['example']
        if m['k'] != len(m['bank']) or m['depth'] != len(m['layout']):
            raise ValueError('Размеры модели не совпали')
        if full['bank'] != [m['bank']] or full['initial_bank'] != full['bank']:
            raise ValueError('Словарь изменился')
        for key in ('layout', 'initial_layout'):
            if full[key][p] != m[key]:
                raise ValueError(f'{cfg.name}: {key}')
        provider = filters if m['split'] == 'filters' else tasks
        _, _, xe, ye = provider.data(m['split'], m['width'], 0, m['n'])
        with np.load(folder / full['pred_file'], allow_pickle=False) as f:
            pred = f['pred'][p]
        for key, values in [('pred', pred[e]), ('x', xe[p, e]), ('y', ye[p, e])]:
            if m[key] != values.tolist():
                raise ValueError(f'{cfg.name}: {key}')
        check(m)
        y = [forward(m, x.tolist()) for x in xe[p]]
        err = float(np.max(np.abs(y - pred)))
        if not err < 1e-5:
            raise ValueError(f'{cfg.name}: max |Δ|={err}')
        errors[path.name] = err
    if not errors:
        raise ValueError(f'Нет моделей в {folder}')
    return errors


if __name__ == '__main__':
    root = Path(__file__).parent
    model = root / 'mini.json'
    selected = root / 'runs_gpu/main/B16_2_test_16_4_32_transfer_mini.json'
    if model.read_bytes() != selected.read_bytes():
        raise ValueError('mini.json отличается от первого экспорта test')
    print(cost(json.loads(model.read_text())))
    for folder in ('pilot', 'main', 'extra', 'final'):
        errors = verify(root / 'runs_gpu' / folder)
        print(f'{folder}: {len(errors)} моделей, max |Δ|={max(errors.values()):.5g}')

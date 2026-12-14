"""Registered validation/confirmation comparison by parity of source bank."""
import json
import sys
from pathlib import Path

import numpy as np


def paired(root, plan, task, bank, support):
    suffix = '_modal' if plan == 'a27' else ''
    key = f'{suffix}_{task}_100_{bank}_{support}.npz'
    with np.load(root / plan / ('frequency' + key)) as growth, np.load(root / plan / ('static' + key)) as base:
        for field in ('example_id', 'support_id', 'y'):
            np.testing.assert_array_equal(growth[field], base[field])
        for data in (growth, base):
            np.testing.assert_array_equal(data['pred'], data['logits'].argmax(axis=1))
        y = base['y']
        assert len(y) == (750 if plan == 'a27' else 500)
        gains = (growth['pred'] == y) & (base['pred'] != y)
        losses = (growth['pred'] != y) & (base['pred'] == y)
        flips = growth['pred'] != base['pred']
        return np.stack([np.bincount(y[mask], minlength=5) for mask in
                         (np.ones_like(y, dtype=bool), gains, losses, flips)])


def summarize(values, banks):
    counts = values[banks].sum(axis=0)
    n, gains, losses, changes = map(int, counts.sum(axis=1))
    return dict(banks=banks, n=n, gains=gains, losses=losses, changes=changes,
                delta_pp=100 * (gains - losses) / n, changes_pct=100 * changes / n,
                net_by_class=(counts[1] - counts[2]).tolist())


def audit(root):
    result = {}
    for plan, n in [('a27', 3), ('q01', 5)]:
        result[plan] = {}
        for task in ('c10', 'c11'):
            values = np.stack([sum(paired(root, plan, task, b, r) for r in range(3))
                               for b in range(n)])
            groups = {'even': list(range(0, n, 2)), 'odd': list(range(1, n, 2)),
                      'all': list(range(n))}
            if n == 5:
                groups.update(common_even=[0, 2], common_odd=[1], common=[0, 1, 2])
            result[plan][task] = {k: summarize(values, v) for k, v in groups.items()}
    return result


if __name__ == '__main__':
    print(json.dumps(audit(Path(sys.argv[1])), indent=2))

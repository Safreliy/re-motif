"""Descriptive dev effects at matched budgets on seed 180701 (log-PPL additive)."""
import csv
import math
from pathlib import Path
import sys

from .selection18 import compare

EFFECTS = {
    'dense_lr': {'n05': 1, 'n075': -1},
    'matrix_lr': {'m05': 1, 'm075': -1},
    'matrix_vs_dense_05': {'m05': 1, 'n05': -1},
    'matrix_vs_dense_075': {'m075': 1, 'n075': -1},
    'lr_interaction': {'m05': 1, 'm075': -1, 'n05': -1, 'n075': 1},
    'gate_on_matrix_05': {'mg05': 1, 'm05': -1},
    'gated_vs_dense_05': {'mg05': 1, 'n05': -1},
    'xvii_contrast': {'mg05': 1, 'n075': -1},
}


def effects(rows):
    for axis in ('tokens', 'seconds', 'flop'):
        table = {r['run']: r for r in rows if r['axis'] == axis}
        if not table:
            continue
        caps = {r['cap'] for r in table.values()}
        if len(caps) != 1:
            raise ValueError('Different budgets')
        for label, terms in EFFECTS.items():
            if not terms.keys() <= table.keys():
                continue
            diff = math.fsum(table[k]['nll']*sign for k, sign in terms.items())
            yield dict(axis=axis, cap=next(iter(caps)), effect=label,
                       interpolated=any(table[k]['interpolated'] for k in terms),
                       delta_nll=diff, relative_pct=100*math.expm1(diff))


if __name__ == '__main__':
    records = list(effects(list(compare([Path(p) for p in sys.argv[1:]]))))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(records[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(records)

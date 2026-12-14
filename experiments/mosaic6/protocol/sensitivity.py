"""Descriptive sensitivity: omissions, equal task weight, and discrete precision.

Omitting a task only removes its observations. Downstream learners are unchanged.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from .raw import check
from .stats import PRIMARY


def ranges(values):
    return [float(min(values)), float(max(values))]


def sensitivity(table):
    tasks = np.asarray(table['sequences'])
    out = {}
    for name in PRIMARY:
        row = table['effects'][name]
        mat = np.array(row['by_order_position'], dtype=float)
        good = np.isfinite(mat)
        check(np.array_equal(good.sum(axis=1), np.full(len(tasks), 7)), 'unexpected mask')
        estimate = mat[good].mean()
        check(abs(row['mean']-estimate) < 1e-8, 'primary marginal')
        by_task = {}
        for t in np.unique(tasks):
            group = good & (tasks == t)
            if not group.any():
                continue
            by_task[t] = dict(orders=int(group.sum()), estimate=float(mat[group].mean()),
                              without=float(mat[good & ~group].mean()))
        seeds = np.asarray(row['by_seed'])
        check(len(seeds) >= 2 and len(tasks) >= 2, 'single cluster')
        leave_seed = (seeds.sum()-seeds)/(len(seeds)-1)
        leave_order = {str(o): float(np.mean(np.delete(mat, i, axis=0)[np.delete(good, i, axis=0)]))
                       for i, o in enumerate(table['orders'])}
        out[name] = dict(primary=float(estimate), tasks=by_task,
                         task_equal=float(np.mean([x['estimate'] for x in by_task.values()])),
                         omit_task_range=ranges([x['without'] for x in by_task.values()]),
                         omit_order=leave_order, omit_seed_range=ranges(leave_seed),
                         seed_sign_counts=[int(np.sum(seeds < -1e-10)),
                                           int(np.sum(np.abs(seeds) <= 1e-10)),
                                           int(np.sum(seeds > 1e-10))],
                         point_resolution_pp=0.2/(len(seeds)*len(tasks)*7)*
                         (.5 if name in ('inner', 'transfer', 'transfer_probe') else 1))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('summary', type=Path)
    args = parser.parse_args()
    data = json.loads(args.summary.read_bytes())
    result = {k: sensitivity(table) for k, table in data['c100'].items()}
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()

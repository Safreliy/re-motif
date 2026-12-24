"""Audit ABC25 specialization on an explicitly specified shorter horizon."""
import json
import math
from pathlib import Path
import sys

from .exposure import summarize


def direct(log, frozen, steps):
    assert steps in (7993, 14670, 15954)
    assert (log.parent / 'gpu.receipt.json').is_file()
    result = summarize(log, frozen, expected_steps=steps)
    assert result['seed'] == 25 and result['config']['transfer'] == 'shared_aligned'
    assert [w['step'] for w in result['waves']] == [steps*j//6 for j in range(1,5)]
    header, *rows = map(json.loads, log.read_text().splitlines())
    assert float(header['args']['lr']) == 0.0006
    checks = {}
    for row in rows:
        if 'docs' not in row:
            continue
        i = row['step']
        phase = math.pi * max(0, i-100) / (steps-100)
        lr = 0.0006 * min(i/100, 1) * (0.55 + 0.45 * math.cos(phase))
        assert abs(lr-row['lr']) < 1e-14
        checks[i] = row['lr']
    assert steps in checks
    return dict(steps=steps, train_bytes=8192*steps, lr_checks=checks, **result)


if __name__ == '__main__':
    print(json.dumps(direct(Path(sys.argv[3]), Path(sys.argv[1]), int(sys.argv[2])),
                     separators=(',', ':'), allow_nan=False))

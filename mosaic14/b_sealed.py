"""Read only published sealed results for B and six controls; no model execution."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

if __package__:
    from .b_series import SEEDS, NAMES, estimate
else:
    from b_series import SEEDS, NAMES, estimate

FREEZE = '3e0db09d983a22a418e04ad771773edbbc843b05e3501fd942f3f9ed2e39f164'


def run(root):
    manifest = (root/'freeze.json').read_bytes()
    transfer = json.loads((root/'transfers.json').read_bytes())
    if hashlib.sha256(manifest).hexdigest() != FREEZE or transfer['freeze_sha256'] != FREEZE:
        raise ValueError('freeze mismatch')
    frozen = json.loads(manifest)
    totals, result = {}, dict(seeds=SEEDS, freeze_sha256=FREEZE)
    layout = None
    for name in NAMES:
        rows = []
        for seed in SEEDS:
            key = f'{name}_{seed}'
            record, = [r for r in frozen['runs'] if r['name'] == key]
            raw = (root/key/'sealed.jsonl').read_bytes()
            if hashlib.sha256(raw).hexdigest() != transfer['files'][key]:
                raise ValueError(f'transfer mismatch: {key}')
            row, = map(json.loads,raw.splitlines())
            if (row['event'] != 'sealed' or row['freeze_sha256'] != FREEZE
                    or row['manifest_sha256'] != frozen['manifest_sha256']
                    or any(row[k] != v for k,v in record.items())
                    or row['seed'] != seed or row['tokens'] != 4096*8192
                    or row['config']['lr'] != .0015):
                raise ValueError(f'wrong evaluation: {key}')
            docs = row['docs']
            counts = np.array([d['n_tokens'] for d in docs])
            nll = np.array([d['nll_sum'] for d in docs])
            if layout is None:
                layout = counts
            if ([d['id'] for d in docs] != list(range(128))
                    or not np.array_equal(layout,counts) or counts.sum() != 670806
                    or row['n_tokens'] != 670806
                    or not math.isclose(row['nll_sum'],math.fsum(nll),rel_tol=1e-12)
                    or not math.isclose(row['ppl'],math.exp(math.fsum(nll)/670806),rel_tol=1e-12)):
                raise ValueError(f'document mismatch: {key}')
            rows.append(nll)
        totals[name] = np.stack(rows)
        nats = totals[name].sum(axis=1)/670806
        result[name] = dict(ppl=np.exp(nats).tolist(), geometric_ppl=float(np.exp(nats.mean())))
    result['b_vs'] = {n:estimate(totals['b_mixed']-totals[n], layout) for n in NAMES[1:]}
    return result


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('raw', type=Path)
    print(json.dumps(run(parser.parse_args().raw), indent=2, allow_nan=False))

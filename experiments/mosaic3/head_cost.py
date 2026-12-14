"""Storage projection for a direct affine head on the fixed 8x8 input."""
import argparse
import base64
import hashlib
import json
from pathlib import Path

if __package__:
    from . import recount, stats
else:
    import recount, stats


def estimate(root):
    rows = [r for r in recount.read_jobs(root) if r['method'] == 'head']
    _, cube = stats.cube(rows, ['head'])
    if cube.shape != (4, 20, 5, 1):
        raise ValueError('expected all 400 direct heads')
    saved = {r['id'] for r in recount.read_jobs(root/'models.jsonl.gz')}
    hashes, starts = {}, set()
    for row in rows:
        cfg = row['config']
        if (row['dataset'], row['phase'], row['shot'], cfg['W'], cfg['C'],
                row['stats']['params']) != ('cifar', 'test', 20, 64, 5, 325):
            raise ValueError(row['id'])
        if cfg.get('map_seeds') or cfg.get('common_init') or cfg['batch'] < 100:
            raise ValueError('unexpected seed or batch policy')
        key = (row['task'], row['rep'])
        raw = base64.b64decode(row['pred_b64'], validate=True)
        h = hashlib.sha256(raw).hexdigest()
        if len(raw) != 500 or h != row['pred_hash']:
            raise ValueError('inconsistent prediction hash')
        hashes.setdefault(key, set()).add(h)
        fields = ['map', row['dataset'], row['task'], cfg['seed'], cfg['rep']]
        starts.add(hashlib.sha256(json.dumps(fields).encode()).hexdigest()[:8])
        if row['model'] is not None or row['id'] in saved:
            raise ValueError('saved model available, evaluate Q4: '+row['id'])
    result = dict(models=len(rows), saved=0, header_bits=256, label_bits=40,
                  parameters=325, queries=sum(r['n'] for r in rows))
    result['unique_map_seeds'] = len(starts)
    result['unique_prediction_hashes_by_task_rep'] = {
        f'{t}/{r}':len(hashes[t, r]) for t, r in sorted(hashes)}
    for bits, scales in ((32, 0), (4, 64)):
        raw = result['parameters'] * bits
        pad = -raw % 8
        task = result['label_bits'] + raw + pad + scales
        result['fp32' if bits == 32 else 'q4'] = dict(
            accuracy_percent=stats.interval(cube[..., 0]) if bits == 32 else None,
            scales_bits=scales, padding_bits=pad, task_bits=task,
            total_bits={n:result['header_bits']+task*n for n in (1, 16, 100)})
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('controls', type=Path)
    print(json.dumps(estimate(parser.parse_args().controls), indent=2))

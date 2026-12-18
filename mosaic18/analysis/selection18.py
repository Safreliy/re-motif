"""Compare dev trajectories with shared budgets and explicit interpolation brackets."""
import argparse
import csv
import json
import math
from pathlib import Path
import re
import sys

from mosaic18.eval.validate import unpack


def flop_per_token(variant):
    """Training MAC estimate. Includes causal attention triangle, ignores pointwise ops."""
    width = {'narrow': 512, 'bank:matrix': 1024, 'bank:matrix_gate': 1024}.get(variant)
    if width is None:
        match = re.fullmatch(r'width_bank:w(\d+)(?:_untied)?(?:_gate)?(?:_b_(?:diag_out|diag|perm|rank8))?', variant)
        if not match:
            raise ValueError('Unknown cost model '+variant)
        width = int(match.group(1))
    d = 1024
    extra = (d if '_gate' in variant else 0) + (8*(width+d) if '_rank8' in variant else 0)
    return 6 * (4096*d + 12*(4*d*d + 513*d + 3*width*d + extra))


def bracket(points, cap):
    if not points or not math.isfinite(cap):
        raise ValueError('Missing finite budget')
    for i, (x, y) in enumerate(points):
        if not (0 < x < math.inf and 0 <= y < math.inf and (not i or points[i-1][0] < x)):
            raise ValueError('Invalid curve')
    for i, (x, y) in enumerate(points):
        if x == cap:
            return y, x, x
        if x > cap:
            if i:
                a, b = points[i-1]
                return b + (y-b)*(cap-a)/(x-a), a, x
            break
    raise ValueError('Outside observed budget range')


def read_run(path):
    result = json.loads((path/'result.json').read_bytes())
    args = json.loads((path/'args.json').read_bytes())
    if [args[k] for k in ('batch','context','d','layers','heads','hidden')] != [16,512,1024,12,16,3072]:
        raise ValueError('Unexpected model dimensions')
    if args['seconds'] or result['step'] != args['steps'] or args['seed'] >= 180711:
        raise ValueError('Expected completed fixed-step dev run')
    times = {m['step']:m['seconds'] for m in map(json.loads,(path/'metrics.jsonl').read_text().splitlines())}
    points = {int(p.stem.split('_')[1]):json.loads(p.read_bytes()) for p in path.glob('dev_*.json')}
    points[result['step']] = result['dev']
    cost = flop_per_token(args['variant'])
    rows = []
    for step, stats in sorted(points.items()):
        n, loss = unpack(stats, 'dev')
        rows.append(dict(tokens=8192*step, seconds=times[step], flop=8192*step*cost,
                         nll=float(loss.sum()/n.sum())))
    return args, result, rows


def compare(paths):
    runs = [read_run(path) for path in paths]
    if not runs:
        raise ValueError('No dev runs')
    for args, result, _ in runs:
        if (args['seed'], args['steps'], result['files']) != (
                runs[0][0]['seed'], runs[0][0]['steps'], runs[0][1]['files']):
            raise ValueError('Unpaired data, seeds or schedule')
    for axis in ['tokens', 'seconds', 'flop']:
        eligible = [(path, run) for path, run in zip(paths, runs)
                    if axis != 'seconds' or not run[0].get('probe_a')]
        if not eligible:
            continue
        cap = min(run[2][-1][axis] for _, run in eligible)
        if axis == 'seconds':
            cap = min(cap, 420.)
        if cap < max(run[2][0][axis] for _, run in eligible):
            continue
        for path, (args, result, rows) in eligible:
            val, low, high = bracket([(p[axis], p['nll']) for p in rows], cap)
            yield dict(run=path.name, variant=args['variant'], seed=args['seed'], steps=args['steps'],
                       graph=bool(args.get('graph')), params=result['params'], axis=axis, cap=cap,
                       low=low, high=high, interpolated=low!=high, nll=val, ppl=math.exp(val))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('runs', nargs='+', type=Path)
    rows = list(compare(parser.parse_args().runs))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)

"""Generate both the immutable preregistered manifest and its operator queue."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re

SEEDS = (180711, 180712, 180713)


def recipe_args(recipe):
    allowed = {'variant', 'lr', 'ffn_lr', 'local_lr'}
    if recipe.keys() - allowed or not {'variant', 'lr'} <= recipe.keys():
        raise ValueError('Unexpected or missing recipe option')
    out = []
    for key, value in sorted(recipe.items()):
        if key != 'variant' and not (0 < value < .1):
            raise ValueError('Invalid learning rate')
        out += ['--' + key.replace('_', '-'), str(value)]
    return out


def check_map(variant, info):
    """Require all three roles to reuse live physical weights across depths."""
    tile = info['tile']
    layout = info['maps']
    width = info['width']
    match = re.fullmatch(r'width_bank:w(640|768|896|1024|1536)(?:_gate)?(?:_b_(?:diag_out|diag|perm|rank8))?', variant)
    if variant in ('bank:matrix', 'bank:matrix_gate'):
        expected = (1024, 1024)
    elif match:
        expected = (128, int(match.group(1)))
    else:
        raise ValueError('Require a bank with repeated use')
    if (tile, width) != expected or len(layout) != 12:
        raise ValueError('Unexpected FFN layout')
    for j, role in enumerate('GUD'):
        refs = [0] * (6144 // tile)
        for layer in layout:
            ids = {row[j] for row in layer}
            if len(ids) != len(layer) or len(ids)*tile != width:
                raise ValueError('Unexpected within-layer sharing')
            for idx in ids:
                if not 0 <= idx < len(refs):
                    raise ValueError('Invalid physical index')
                refs[idx] += 1
        if refs != info['refs'][role] or not min(refs) or max(refs) < 2:
            raise ValueError('No sharing or dead weights')


def freeze(recipes, package, graph=False):
    if not package or not any(p.endswith('train.py') for p in package):
        raise ValueError('Missing training package')
    if not all(re.fullmatch('[a-f0-9]{64}', h) for h in package.values()):
        raise ValueError('Expected SHA256 per file')
    dense, bank = recipes
    if dense['variant'] != 'narrow' or bank['variant'] == 'narrow':
        raise ValueError('Expected dense then bank')
    jobs = []
    pairs = {}
    for seed in SEEDS:
        ids = ['d%d' % seed, 'b%d' % seed]
        pairs[str(seed)] = ids
        for side in ([1, 0] if seed == 180712 else [0, 1]):
            name = ids[side]
            args = ['-m', 'mosaic18.train', '--seed', str(seed), '--seconds', '420',
                    '--steps', '8192', '--eval-every', '0', '--save', '--out', 'runs/'+name]
            args.extend(recipe_args(recipes[side]))
            if graph:
                args.append('--graph')
            jobs.append(dict(id=name, args=args, gib=.30))
    return dict(baseline=dense['variant'], candidate=bank['variant'], pairs=pairs,
                recipes=recipes, package=package, jobs=jobs,
                created_utc=datetime.now(timezone.utc).isoformat())


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('recipes', type=Path)
    parser.add_argument('package', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('bank_run', type=Path, help='Selected dev run with args.json and ffn.json')
    parser.add_argument('--graph', action='store_true')
    options = parser.parse_args()
    manifest = freeze(json.loads(options.recipes.read_bytes()), json.loads(options.package.read_bytes()), options.graph)
    args = json.loads((options.bank_run/'args.json').read_bytes())
    if any(args.get(k) != manifest['recipes'][1].get(k) for k in ('variant','lr','ffn_lr','local_lr')):
        raise ValueError('Selected bank recipe differs from dev run')
    layout = json.loads((options.bank_run/'ffn.json').read_bytes())
    check_map(args['variant'], layout)
    manifest['bank_map'] = layout
    manifest['bank_source'] = options.bank_run.name
    with options.output.open('x', encoding='utf8') as out:
        json.dump(manifest, out, indent=2, allow_nan=False)
    print(json.dumps(manifest['jobs']))

"""Select global and grouped dev leaders by endpoint NLL, without probe timings."""
import json
from pathlib import Path
import sys

from .queue18 import fragment
from .promote18 import promote
from .selection18 import read_run


def choose(runs):
    groups = {}
    hashes = set()
    for stage in ('lower', 'boundary'):
        for job in fragment(stage):
            name = job['id']
            args, result, rows = read_run(runs/name)
            if args['seed'] != 180701 or args['steps'] != 2048:
                raise ValueError('Wrong pilot seed or duration')
            hashes.add((result['init_rest_sha256'], result['stream_sha256']))
            argv = job['args']
            for flag in ['--lr', '--ffn-lr']:
                expected = float(argv[argv.index(flag)+1]) if flag in argv else None
                if args.get(flag[2:].replace('-', '_')) != expected:
                    raise ValueError('Unexpected rate '+name)
            if args['variant'] != argv[argv.index('--variant')+1]:
                raise ValueError('Unexpected architecture')
            key = (name[0], 'global' if args.get('ffn_lr') is None else 'group')
            groups.setdefault(key, []).append((rows[-1]['nll'], result['params'], name, args))
    if len(hashes) != 1:
        raise ValueError('Unmatched pilots')
    for (side, kind), candidates in sorted(groups.items()):
        loss, _, name, args = min(candidates)
        old = {'np05':'n05','np075':'n075','mp05':'m05','mp075':'m075'}.get(name)
        if old:
            prior, _, _ = read_run(runs/old)
            for key in ['variant', 'lr', 'ffn_lr', 'local_lr', 'seed']:
                if args.get(key) != prior.get(key):
                    raise ValueError('Existing recipe mismatch')
            if prior['steps'] != 8192:
                raise ValueError('Expected long confirmation')
        print(name, kind, loss, old or 'new', file=sys.stderr)
        if not old:
            yield promote('long'+name, args)


if __name__ == '__main__':
    print(json.dumps(list(choose(Path(sys.argv[1]))), indent=2))

"""Verify the primary freeze and mirrored scores without access to checkpoints."""
import argparse
import json
import math
from pathlib import Path

from .final import digest, manifest, require
from .main_dev import summarize
from .paired import unpack


def verify(root, sha, sealed):
    plan = json.loads(Path(__file__).with_name('pairs.json').read_bytes())
    summarize(root)
    ids = [name for pair in plan[0]['pairs'].values() for name in pair]
    path = root/'freeze.json'
    require(digest(path) == sha, 'unexpected freeze hash')
    frozen = json.loads(path.read_bytes())
    require(frozen == manifest(root, plan, streamed=ids), 'metadata changed')
    if sealed:
        marker = json.loads((root/'sealed-started.json').read_bytes())
        require(marker['manifest_sha256'] == sha, 'wrong sealed marker')
    for split in (['dev', 'sealed'] if sealed else ['dev']):
        path = root/(split+'-result.json')
        data = json.loads(path.read_bytes())
        require(data['manifest_sha256'] == sha and data['split'] == split and
                data['contrasts'] == plan and set(data['scores']) == set(ids), split)
        exact = 0
        for run, stats in data['scores'].items():
            unpack(stats, split)
            if split == 'dev':
                ref = json.loads((root/run/'result.json').read_bytes())['dev']
                require(math.isclose(ref['ppl'], stats['ppl'], rel_tol=1e-5), run)
                exact += sum(a == b for a,b in zip(ref['docs'], stats['docs']))
        print(split, digest(path), len(ids), 'models', f'{exact}/360 exact docs' if split == 'dev' else '')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('runs', type=Path)
    p.add_argument('sha256')
    p.add_argument('--sealed', action='store_true')
    args = p.parse_args()
    verify(args.runs, args.sha256, args.sealed)

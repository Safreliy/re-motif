"""Emit ONE evaluation queue entry after inspection of the latest mirror.

The operator runs verification independently between dev and sealed stages.
No automatic transition to holdout evaluation.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re


def make_task(root, mode, expected):
    if not re.fullmatch('[0-9a-f]{64}', expected):
        raise ValueError('SHA256')
    freeze = root / 'freeze.json'
    plan = json.loads(freeze.read_bytes())
    stage_file = freeze if mode == 'weights' else root / 'weights-manifest.json'
    if hashlib.sha256(stage_file.read_bytes()).hexdigest() != expected:
        raise ValueError(stage_file)
    ids = [run for pair in plan['pairs'].values() for run in pair]
    if len(ids) != 6 or len(set(ids)) != 6:
        raise ValueError('incomplete pairs')
    for run in ids:
        if not re.fullmatch('[a-zA-Z0-9_-]+', run):
            raise ValueError('id')
        result = json.loads((root / run / 'result.json').read_bytes())
        if result['seconds'] < 420 or len(result['sha256']) != 64:
            raise ValueError(run)
    targets = {'weights':'weights-manifest.json', 'dev':'dev-result.json',
               'sealed':'sealed-result.json'}
    if (root / targets[mode]).exists() or (root / 'sealed-started.json').exists():
        raise ValueError('existing marker or result')
    if mode == 'sealed':
        dev = json.loads((root / 'dev-result.json').read_bytes())
        if dev['manifest_sha256'] != expected or sorted(dev['scores']) != sorted(ids):
            raise ValueError('missing dev validation')
    source = {'weights':'.', 'dev':r'D:\MosaicXV\extended',
              'sealed':r'D:\MosaicXV\sealed15'}[mode]
    return dict(id='eval_'+mode, args=['-m','mosaic18.eval.final',mode,'runs',
                                      source,'--sha256',expected], gib=.01)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['weights','dev','sealed'])
    p.add_argument('expected')
    p.add_argument('--root', type=Path, default=Path('mosaic18/runs'))
    a = p.parse_args()
    print(json.dumps([make_task(a.root, a.mode, a.expected)]))

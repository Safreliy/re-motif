"""Verify mirrored metadata without checkpoints or access to corpus files."""
import argparse
from pathlib import Path
from .final import digest, manifest, read, require, verify_scores


def verify(root, freeze_sha, weights_sha, sealed=False):
    require(digest(root/'freeze.json') == freeze_sha, 'freeze')
    plan = read(root/'freeze.json')
    path = root/'weights-manifest.json'
    require(digest(path) == weights_sha, 'manifest')
    frozen = read(path)
    ids = [run for pair in plan['pairs'].values() for run in pair]
    require(frozen == manifest(root, plan, ids), 'weights metadata')
    verify_scores(root, frozen, weights_sha, 'dev')
    if sealed:
        marker = read(root/'sealed-started.json')
        require(marker == dict(manifest_sha256=weights_sha,
                               dev_sha256=digest(root/'dev-result.json')), 'marker')
        verify_scores(root, frozen, weights_sha, 'sealed')
    for split in (['dev','sealed'] if sealed else ['dev']):
        print(split, digest(root/(split+'-result.json')), len(ids), 'verified')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('freeze_sha')
    parser.add_argument('weights_sha')
    parser.add_argument('--sealed', action='store_true')
    verify(**vars(parser.parse_args()))

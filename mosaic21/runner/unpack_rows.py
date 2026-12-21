"""Index a SHA-bound operator JSONL mirror for the immutable scorer."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import run


def main(args):
    manifest = json.loads(run.read_checked(args.manifest,args.manifest_sha))
    if args.arm not in manifest['arms']:
        raise ValueError('arm was not sealed')
    ids = manifest['task_ids']
    locations = {task:(i,tokens) for i,(task,tokens) in enumerate(zip(ids,manifest['token_sha256s'],strict=True))}
    if len(locations) != len(ids):
        raise ValueError('duplicate task in the sealed manifest')
    if args.identity:
        identity = json.loads(run.read_checked(args.identity,args.identity_sha))
        if identity['arm'] != args.arm or identity['manifest'] != args.manifest_sha:
            raise ValueError('raw identity differs from sealed experiment')
        if 'recipe' in identity and identity['recipe'] != manifest['arm_recipe_sha256'][args.arm]:
            raise ValueError('raw recipe differs from sealed experiment')
    else:
        identity = dict(arm=args.arm, manifest=args.manifest_sha)
    data = run.read_checked(args.raw,args.raw_sha)
    positions = {}
    for line in data.splitlines(keepends=True):
        if not line.strip():
            continue
        row = json.loads(line.decode('utf-8-sig'))
        key = row['id']
        if key not in locations or row['arm'] != args.arm:
            raise ValueError(f'unknown task or unexpected arm: {key}')
        i, tokens = locations[key]
        if i in positions or row['token_sha256'] != tokens:
            raise ValueError(f'duplicate task or token SHA mismatch: {key}')
        positions[i] = line
    args.output.mkdir()
    run.atomic_row(args.output/'identity.json',identity)
    for i,line in sorted(positions.items()):
        with (args.output/f'task-{i:05}.json').open('xb') as stream:
            stream.write(line)
    summary = dict(arm=args.arm, manifest_sha256=args.manifest_sha, mirror_sha256=args.raw_sha,
                   shares=len(positions), expected=len(ids), missing=[ids[i] for i in range(len(ids)) if i not in positions])
    run.atomic_row(args.output/'mirror-receipt.json',summary)
    print(json.dumps(summary,ensure_ascii=False))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--manifest',type=Path,required=True)
    cli.add_argument('--manifest-sha',required=True)
    cli.add_argument('--raw',type=Path,required=True)
    cli.add_argument('--raw-sha',required=True)
    cli.add_argument('--arm',required=True)
    cli.add_argument('--identity',type=Path)
    cli.add_argument('--identity-sha')
    cli.add_argument('--output',type=Path,required=True)
    args = cli.parse_args()
    if bool(args.identity) != bool(args.identity_sha):
        cli.error('identity and its SHA must be supplied together')
    main(args)

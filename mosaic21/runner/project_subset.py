"""Reuse full CUDA answers in a predeclared balanced subset without another inference run."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run


def main(args):
    full_sha = run.sha(args.full)
    subset_sha = run.sha(args.subset)
    full = json.loads(run.read_checked(args.full, args.full_sha))
    subset = json.loads(run.read_checked(args.subset, args.subset_sha))
    for key in ('split','protocol_sha256','source_rows_sha256','tokenizer_sha256','eos_ids','task_timeout_seconds'):
        if subset[key] != full[key]:
            raise ValueError(f'full/subset mismatch: {key}')
    for key in ('task_ids','token_sha256s'):
        if full[key][:len(subset[key])] != subset[key]:
            raise ValueError(f'subset is not the frozen prefix: {key}')
    if len(full['task_ids']) != 300 or len(subset['task_ids']) != 75:
        raise ValueError('unexpected full/subset size')
    for key, counts in (('full',full['domain_counts']), ('subset',subset['domain_counts'])):
        expected = 100 if key == 'full' else 25
        if counts != {'sql':expected,'python':expected,'documents':expected}:
            raise ValueError(f'unbalanced {key} domain counts')
    identity = json.loads((args.generation/'identity.json').read_bytes())
    arm = identity['arm']
    if (identity['manifest'] != full_sha or arm not in subset['arms'] or arm not in full['arms']
        or full['arm_recipe_sha256'][arm] != subset['arm_recipe_sha256'][arm]):
        raise ValueError('projection model/manifest mismatch')
    args.output.mkdir()
    run.atomic_row(args.output/'identity.json', dict(arm=arm, manifest=subset_sha, full_manifest=full_sha))
    for i, (task_id, token_sha) in enumerate(zip(subset['task_ids'], subset['token_sha256s'], strict=True)):
        filename = f'task-{i:05}.json'
        row_path = args.generation / filename
        if not row_path.is_file():
            continue
        row_bytes = row_path.read_bytes()
        row = json.loads(row_bytes)
        if (row['id'], row['arm'], row['token_sha256']) != (task_id, arm, token_sha):
            raise ValueError(f'wrong raw row: {task_id}')
        with (args.output/filename).open('xb') as stream:
            stream.write(row_bytes)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--full', required=True,type=Path)
    cli.add_argument('--full-sha', required=True)
    cli.add_argument('--subset', required=True,type=Path)
    cli.add_argument('--subset-sha', required=True)
    cli.add_argument('--generation', required=True,type=Path)
    cli.add_argument('--output', required=True,type=Path)
    main(cli.parse_args())

"""One descriptive check of formatting after the full-answer comparison is sealed."""

import argparse
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyse
import run
import score


def first_line(text, domain):
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return None
    candidate = lines[0]
    if domain == 'documents':
        candidate = re.sub(r'^Page\s+(?=[A-Z]\d+\.?$)', '', candidate).removesuffix('.')
    return candidate


def audit_arm(raw_dir, scored, references, fixtures):
    identity = json.loads((raw_dir/'identity.json').read_bytes())
    if identity['arm'] != scored['arm'] or identity['manifest'] != scored['manifest_sha256']:
        raise ValueError('raw arm/manifest differs from sealed scores')
    counts = {domain: dict.fromkeys(('tasks','full_answer_correct','first_line_correct','first_line_only_correct',
                                    'full_answer_only_correct','unparseable_full','empty','eos','cap','timeout','errors'), 0) for domain in score.DOMAINS}
    paired = []
    for i, (ref, scored_row) in enumerate(zip(references, scored['rows'], strict=True)):
        if ref['id'] != scored_row['id'] or ref['domain'] != scored_row['domain'] or ref['source'] != scored_row['source']:
            raise ValueError('scored task/source differs from frozen references')
        path = raw_dir/f'task-{i:05}.json'
        row = json.loads(run.read_checked(path, scored_row['raw_sha256']))
        arm = scored['arm']
        if (row['id'],row['arm'],row['token_sha256']) != (ref['id'],arm,scored_row['token_sha256']):
            raise ValueError('raw row differs from sealed scores')
        domain = ref['domain']
        outcome = counts[domain]
        outcome['tasks'] += 1
        outcome['full_answer_correct'] += scored_row['correct']
        outcome['unparseable_full'] += scored_row['reason'] == 'invalid_answer'
        outcome['empty'] += not row['text'].strip()
        outcome['eos'] += row['stop'] == 'eos'
        outcome['cap'] += row['stop'] == 'token_limit'
        timeout = row['stop'] == 'timeout' or row['status'] == 'timeout'
        eligible = row['status'] == 'ok' and row['stop'] in ('eos', 'token_limit')
        outcome['timeout'] += timeout
        outcome['errors'] += not eligible and not timeout
        original = scored_row['correct']
        if not eligible and original:
            raise ValueError(f'failed generation has a positive sealed score: {row["id"]}')
        candidate = first_line(row['text'], domain) if eligible else None
        first = 0 if candidate is None else score.score(ref, {**row, 'text':candidate}, fixtures)[0]
        outcome['first_line_correct'] += first
        outcome['first_line_only_correct'] += first > original
        outcome['full_answer_only_correct'] += original > first
        paired.append(dict(id=ref['id'], domain=domain, source=ref['source'],
                           raw_sha256=scored_row['raw_sha256'], full_answer_correct=original,
                           first_line_correct=first))
    return dict(arm=scored['arm'], domains=counts, rows=paired)


def main(args):
    if args.output.exists():
        raise FileExistsError('format diagnostic already exists')
    protocol = json.loads(run.read_checked(args.format_binding, args.format_binding_sha))
    if (run.sha(Path(__file__)) != protocol['script_sha256']
        or run.sha(Path(score.__file__)) != protocol['primary_scorer_sha256']):
        raise ValueError('format rule does not match the pre-opening binding')
    primary = json.loads(run.read_checked(args.primary, args.primary_sha))
    a,b = packages = [json.loads(path.read_bytes()) for path in (args.scored_a,args.scored_b)]
    manifest_sha = primary['manifest_sha256']
    manifest = json.loads(run.read_checked(args.manifest, manifest_sha))
    if ((a['arm'],b['arm']) != ('shared2001','dp6') or 'macro' not in primary
        or primary != analyse.quality(a,b,manifest,manifest_sha)):
        raise ValueError('complete fixed H1 result is required before the format audit')
    rows = run.jsonl(run.read_checked(args.references, manifest['reference_sha256']))
    if ([row['id'] for row in rows] != manifest['task_ids']
        or manifest['protocol_sha256'] != protocol['protocol_sha256']
        or manifest['scorer_sha256'] != protocol['primary_scorer_sha256']
        or manifest['reference_sha256'] != protocol['heldout_references_sha256']):
        raise ValueError('format audit has a different manifest or reference binding')
    fixtures = args.fixtures.resolve()
    for path, digest in manifest['fixtures_sha256'].items():
        if run.sha(run.on_root(fixtures,path)) != digest:
            raise ValueError(f'format audit fixture SHA: {path}')
    results = [audit_arm(root, package, rows, fixtures)
               for root, package in zip((args.raw_a,args.raw_b), packages, strict=True)]
    run.atomic_row(args.output, dict(
        state='descriptive_format_check',
        manifest_sha256=primary['manifest_sha256'],
        primary_sha256=args.primary_sha,
        format_binding_sha256=args.format_binding_sha,
        arms=results,
    ))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--format-binding', required=True,type=Path)
    cli.add_argument('--format-binding-sha', required=True)
    cli.add_argument('--primary', required=True,type=Path)
    cli.add_argument('--primary-sha', required=True)
    cli.add_argument('--scored-a', required=True,type=Path)
    cli.add_argument('--scored-b', required=True,type=Path)
    cli.add_argument('--raw-a', required=True,type=Path)
    cli.add_argument('--raw-b', required=True,type=Path)
    cli.add_argument('--manifest', required=True,type=Path)
    cli.add_argument('--references', required=True,type=Path)
    cli.add_argument('--fixtures', required=True,type=Path)
    cli.add_argument('--output', required=True,type=Path)
    main(cli.parse_args())

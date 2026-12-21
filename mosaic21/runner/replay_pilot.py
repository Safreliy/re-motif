"""Reproduce the two open CUDA pilot scores from compact GPU delivery files."""

import argparse
from datetime import datetime
import json
import re
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyse
import run
import score


def summarize_open(scored, raw, references, prompts, fixtures, eos):
    """Describe formatting with a separate post-hoc check, without changing task scores."""
    result = {}
    by_id = {row['id']: row for row in scored}
    for ref, row, prompt in zip(references, raw, prompts, strict=True):
        if ref['id'] != row['id'] or prompt['id'] != row['id']:
            raise ValueError('open formatting audit ID order')
        domain = ref['domain']
        scores = result.setdefault(domain, dict.fromkeys((
            'tasks', 'eos', 'cap', 'empty', 'unparseable', 'correct', 'correct_first_line_but_full_failed',
            'multiline', 'repeats_task_or_instruction', 'stopping_inconsistent',
        ), 0))
        scores['tasks'] += 1
        scored_row = by_id[row['id']]
        lines = [line.strip() for line in row['text'].splitlines() if line.strip()]
        stop = row['stop']
        ids = row['output_ids']
        scores['eos'] += stop == 'eos'
        scores['cap'] += stop == 'token_limit'
        scores['empty'] += not lines
        scores['unparseable'] += scored_row['reason'] == 'invalid_answer'
        scores['correct'] += scored_row['correct']
        scores['multiline'] += len(lines) > 1
        visible_tail = '\n'.join(lines[1:])
        if re.search(r'(?:^|\n)(?:use the source text|source text:|question:|do not |stop\b|keep the (?:output|response))',
                     visible_tail, re.IGNORECASE):
            scores['repeats_task_or_instruction'] += 1
        proper_stop = (
            bool(ids) and len(ids) <= prompt['max_new_tokens'] and not (set(ids[:-1]) & eos)
            and ((stop == 'eos' and ids[-1] in eos)
                 or (stop == 'token_limit' and len(ids) == prompt['max_new_tokens'] and ids[-1] not in eos))
        )
        scores['stopping_inconsistent'] += not proper_stop
        if len(lines) > 1 and not scored_row['correct']:
            first = lines[0]
            if domain == 'documents':
                first = re.sub(r'^Page\s+(?=[A-Z]\d+\.?$)', '', first).removesuffix('.')
            first_score, _ = score.score(ref, dict(status='ok', text=first), fixtures)
            scores['correct_first_line_but_full_failed'] += first_score
    return result


def main(args):
    input_dir = args.delivery
    output = args.output
    output.mkdir()
    manifest_path = input_dir / 'manifest.json'
    manifest = json.loads(run.read_checked(manifest_path, args.manifest_sha))
    if manifest['split'] != 'open':
        raise ValueError('pilot replay accepts only open prompt collection')
    prompts = run.jsonl(run.read_checked(input_dir/'prompts.jsonl', manifest['prompt_sha256']))
    index = manifest['task_ids']
    if (len(index) != len(set(index)) or [task['id'] for task in prompts] != index
        or [task['token_sha256'] for task in prompts] != manifest['token_sha256s']):
        raise ValueError('open manifest prompt coverage')
    references = run.jsonl(run.read_checked(args.references, manifest['reference_sha256']))
    scores, directories, receipts, hashes, formatting = {}, {}, {}, {}, {}
    eos = set(manifest['eos_ids'])
    for arm, expected in (('shared2001',args.shared_sha),('dp6',args.dp6_sha)):
        rows = run.jsonl(run.read_checked(input_dir/f'{arm}.jsonl', expected))
        if ([row['id'] for row in rows] != index or any(row['arm'] != arm for row in rows)
            or [row['token_sha256'] for row in rows] != manifest['token_sha256s']):
            raise ValueError(f'open output coverage: {arm}')
        target = output / arm
        target.mkdir()
        run.atomic_row(target/'identity.json', dict(arm=arm, manifest=args.manifest_sha))
        for i, row in enumerate(rows):
            run.atomic_row(target/f'task-{i:05}.json', row)
        receipt_path = input_dir/f'{arm}-receipt.json'
        receipt = json.loads(receipt_path.read_bytes())
        if receipt['rc'] != 0 or receipt['script_sha256'] != manifest['runner_sha256']:
            raise ValueError(f'pilot runtime ledger: {arm}')
        receipts[arm] = receipt
        hashes[arm] = dict(rows=expected, receipt=run.sha(receipt_path))
        measured_tasks = sum(row['elapsed_s'] for row in rows)
        overhead = receipt['seconds'] - measured_tasks
        if overhead < 0:
            raise ValueError(f'negative pilot overhead: {arm}')
        run.atomic_row(target/'receipt-overhead.json', {'seconds':overhead, 'source':run.sha(receipt_path)})
        scored = output/f'scored-{arm}.json'
        score.main(argparse.Namespace(arm=arm, manifest=manifest_path, manifest_sha=args.manifest_sha,
                                      references=args.references, fixtures=args.fixtures,
                                      generation=target, output=scored))
        formatting[arm] = summarize_open(json.loads(scored.read_bytes())['rows'], rows, references, prompts,
                                         args.fixtures.resolve(), eos)
        scores[arm] = scored
        directories[arm] = target
    if receipts['shared2001']['plan_sha256'] != receipts['dp6']['plan_sha256']:
        raise ValueError('open arms do not share a scheduler plan')
    hours = (datetime.fromisoformat(args.queue_stop) - datetime.fromisoformat(args.capacity_anchor)).total_seconds()
    plan = analyse.pilot(argparse.Namespace(
        a=scores['shared2001'], b=scores['dp6'], raw_a=directories['shared2001'], raw_b=directories['dp6'],
        remaining_seconds=hours, reserved_seconds=args.reserve_seconds, eligible_per_domain=100,
        source_families_per_domain=25,
    ))
    plan['open_paired']['state'] = 'open_descriptive'
    plan.update(open_generation_format=formatting,
                open_format_diagnostic='For failed multiline responses only, test first nonempty line. In documents remove a final period and bare Page prefix for a code. This post-hoc check does not alter any task score.',
                source_hashes=hashes, primary_queue_stop_utc=args.queue_stop,
                capacity_anchor_utc=args.capacity_anchor, status='open_pilot_planning_only')
    run.atomic_row(output/'pilot-capacity.json',plan)
    if args.compact_output:
        run.atomic_row(args.compact_output, plan)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--delivery',required=True,type=Path)
    cli.add_argument('--manifest-sha',required=True)
    cli.add_argument('--shared-sha',required=True)
    cli.add_argument('--dp6-sha',required=True)
    cli.add_argument('--references',required=True,type=Path)
    cli.add_argument('--fixtures',required=True,type=Path)
    cli.add_argument('--output',required=True,type=Path)
    cli.add_argument('--compact-output',type=Path)
    cli.add_argument('--capacity-anchor',required=True)
    cli.add_argument('--queue-stop',required=True)
    cli.add_argument('--reserve-seconds',required=True,type=float)
    main(cli.parse_args())

"""Reconcile the timed FP8 generation rows with their score and operational receipts."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyse
from replay_primary_integrity import pref_count, read, require
import run


def timings(tasks):
    def distribution(values):
        order = sorted(values)
        return dict(min=order[0], median=median(order), p95=order[math.ceil(.95 * len(order)) - 1],
                    max=order[-1], total=sum(values))

    return dict(count=len(tasks), statuses=dict(Counter(t['status'] for t in tasks)),
                stops=dict(Counter(t['stop'] for t in tasks)),
                empty_decoded_text=sum(t['empty_decoded_text'] for t in tasks),
                zero_token_generations=sum(t['output_token_ids']==0 for t in tasks),
                terminal_eos_ids=sum(t['terminal_eos_id'] for t in tasks),
                elapsed_s=distribution([t['elapsed_s'] for t in tasks]),
                output_token_ids=distribution([t['output_token_ids'] for t in tasks]),
                tokens_without_terminal_eos=distribution([t['tokens_without_terminal_eos'] for t in tasks]))


def main(args):
    root = args.delivery
    evidence = root / 'evidence'
    summary = json.loads(run.read_checked(root / 'summary.json', args.summary_sha))
    observed = json.loads(run.read_checked(root / 'timing-placement.json', args.timing_sha))
    seal = summary['seal_sha256']
    manifest = json.loads(run.read_checked(evidence / 'subset-manifest.json', seal))
    ids = manifest['task_ids']
    timeout = manifest['task_timeout_seconds']
    plan = summary['plan_sha256']
    launch = json.loads(run.read_checked(evidence / 'run06-teacher-launch.json', summary['launch_sha256']))
    job, = launch['plan']['jobs']
    flags = job['args']
    identity = read(evidence / 'teacher' / 'identity.json')
    require(len(ids)==len(set(ids))==75 and timeout==observed['task_timeout_seconds']==180
            and flags[0]=='generate' and flags[flags.index('--batch')+1]=='1'
            and identity==dict(arm='teacher', manifest=seal, binding=flags[flags.index('--binding-sha')+1],
                               mode='generate', batch=1, pilot_rounds=0), 'teacher generation cohort and identity')
    require(launch['execution']['heldout_input']['prompt_sha256']==manifest['prompt_sha256'], 'teacher prompts')
    expected = summary['arms']['teacher']
    watchdog = read(evidence / 'watchdog.json')
    receipt = read(evidence / 'teacher' / 'receipt.json')
    require(receipt==expected['receipt'] and receipt['rc']==watchdog['rc']==0 and watchdog['state']=='done'
            and plan==receipt['plan_sha256']==watchdog['plan_sha256']==read(evidence/'binding.json')['plan_sha256']
            and receipt['script_sha256']==job['sha256']==run.sha(Path(__file__).with_name('teacher_run.py')),
            'teacher generation receipts')
    log_path = evidence/'teacher'/'timing.jsonl'
    log_source = read(evidence/'teacher'/'timing-source.json')
    log = run.jsonl(run.read_checked(log_path, log_source['filtered_sha256']))
    committed = pref_count(log, 'task_committed')
    require(len(committed)==log_source['commits']==observed['completed_journal_events']==75
            and [r['id'] for r in committed]==ids, 'teacher generation commit roster')
    phases = [row for row in log if row['event'] in ('preflight','teacher_init','mixer_and_head_load','done')]
    require(phases==observed['startup_and_summary_events'], 'teacher generation load phases')
    forwards = defaultdict(list)
    transfer_keys = tuple(observed['nominal_transfer_bytes'])
    for row in pref_count(log, 'forward'):
        forwards[row['id']].append(row)
    metrics = {key:sum(row[key] for group in forwards.values() for row in group) for key in transfer_keys}
    require(metrics==observed['nominal_transfer_bytes'] and set(forwards)==set(ids), 'teacher nominal transfer totals')
    raw_sha = expected['sha256']
    lines = run.read_checked(root/'teacher.jsonl', raw_sha).splitlines(keepends=True)
    scores = read(args.scored)
    require(scores['manifest_sha256']==seal and scores['arm']=='teacher' and scores['expected']==75
            and scores['missing']==[] and observed['output_sha256']==raw_sha and len(lines)==expected['rows']==75,
            'teacher generation scoring binding')
    tasks = []
    eos = set(manifest['eos_ids'])
    for task, token_sha, line, scored, event in zip(ids, manifest['token_sha256s'], lines, scores['rows'], committed, strict=True):
        row = json.loads(line)
        signature = (task, 'teacher', token_sha)
        require(all((r['id'],r['arm'],r['token_sha256'])==signature for r in (row, scored))
                and scored['raw_sha256']==sha256(line).hexdigest() and scored['correct'] in (0,1)
                and (row['stop'],row['elapsed_s'])==(event['stop'],event['elapsed_s']), f'teacher task {task}')
        tokens = row['output_ids']
        domain = scored['domain']
        terminal = bool(tokens and tokens[-1] in eos)
        elapsed = row['elapsed_s']
        stop, status = row['stop'], row['status']
        calls = forwards[task]
        full = sum(call['completed_layers']==40 for call in calls)
        require(math.isfinite(elapsed) and elapsed>0 and not eos.intersection(tokens[:-1])
                and len(tokens)==full and len(tokens)<={'sql':128,'python':64,'documents':64}[domain]
                and ((stop=='timeout' and status=='timeout' and elapsed>=timeout and scored['correct']==0
                      and len(calls)==full+1 and calls[-1]['completed_layers']<40)
                     or (stop=='eos' and status=='ok' and elapsed<timeout and terminal and len(calls)==full)),
                f'teacher stopping rule {task}')
        tasks.append(dict(id=task, domain=domain, elapsed_s=elapsed, stop=stop, status=status,
                          empty_decoded_text=not row['text'].strip(), output_token_ids=len(tokens),
                          terminal_eos_id=terminal, tokens_without_terminal_eos=len(tokens)-terminal,
                          observed_forward_calls=len(calls)))
    total = timings(tasks)
    domains = {d:timings([task for task in tasks if task['domain']==d]) for d in analyse.DOMAINS}
    require(tasks==observed['tasks'] and total==observed['total'] and domains==observed['domains']
            and total['stops']==expected['stops'] and total['statuses']==expected['statuses'], 'teacher timing statistics')
    run.atomic_row(args.output, dict(
        summary_sha256=args.summary_sha, timing_sha256=args.timing_sha, seal_sha256=seal,
        launch_sha256=summary['launch_sha256'], plan_sha256=plan, raw_sha256=raw_sha,
        timing_log_sha256=log_source['filtered_sha256'], timing_source_sha256=log_source['source_sha256'],
        task_timeout_seconds=timeout, tasks=tasks, total=total, domains=domains,
        nominal_transfer_bytes=metrics, phases=phases, memory_peaks_bytes=observed['memory_peaks_bytes'],
        completed_utc=receipt['utc'], receipt_seconds=receipt['seconds'], identity=identity,
    ))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--delivery', type=Path, required=True)
    cli.add_argument('--summary-sha', required=True)
    cli.add_argument('--timing-sha', required=True)
    cli.add_argument('--scored', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    main(cli.parse_args())

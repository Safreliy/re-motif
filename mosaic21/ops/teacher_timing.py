"""Summarize committed teacher generation and layer-streaming telemetry."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import statistics


TRANSFER = ('nominal_routed_h2d_bytes', 'nominal_activation_h2d_bytes',
            'nominal_activation_d2h_bytes')
MEMORY = ('cuda_peak_allocated', 'cuda_peak_reserved', 'cpu_peak_working_set_bytes')
STARTUP = {'preflight', 'teacher_init', 'mixer_and_head_load', 'done'}


def timings(values):
    ordered = sorted(values)
    return dict(min=ordered[0], median=statistics.median(ordered),
                p95=ordered[math.ceil(0.95 * len(ordered)) - 1], max=ordered[-1], total=sum(ordered))


def aggregate(tasks):
    return dict(count=len(tasks), statuses=Counter(row['status'] for row in tasks),
                stops=Counter(row['stop'] for row in tasks),
                elapsed_s=timings([row['elapsed_s'] for row in tasks]),
                output_token_ids=timings([row['output_token_ids'] for row in tasks]),
                tokens_without_terminal_eos=timings([row['tokens_without_terminal_eos'] for row in tasks]),
                terminal_eos_ids=sum(row['terminal_eos_id'] for row in tasks),
                empty_decoded_text=sum(row['empty_decoded_text'] for row in tasks),
                zero_token_generations=sum(row['output_token_ids'] == 0 for row in tasks))


def summarize(output, seal, logs):
    output_bytes, seal_bytes = output.read_bytes(), seal.read_bytes()
    manifest = json.loads(seal_bytes)
    rows = [json.loads(line) for line in output_bytes.splitlines()]
    task_ids = manifest['task_ids']
    if ([row['id'] for row in rows] != task_ids or len(task_ids) != len(set(task_ids))
            or [row['token_sha256'] for row in rows] != manifest['token_sha256s']
            or any(row['arm'] != 'teacher' for row in rows)):
        raise ValueError('teacher task coverage or token binding')
    by_id = {row['id']: row for row in rows}
    committed = Counter()
    forwards = defaultdict(list)
    startup, hashes, peaks = [], {}, Counter()
    placement = set()
    for path in logs:
        raw = path.read_bytes()
        log_id = f'{path.parent.name}/{path.name}'
        if log_id in hashes:
            raise ValueError(f'duplicate teacher log ID: {log_id}')
        hashes[log_id] = hashlib.sha256(raw).hexdigest()
        for line in raw.splitlines():
            if not line.startswith(b'{'):
                continue
            row = json.loads(line)
            event = row.get('event')
            if event in STARTUP:
                startup.append(row)
            if event in STARTUP or event == 'forward':
                for key in MEMORY:
                    peaks[key] = max(peaks[key], row.get(key, 0))
                if 'placement' in row:
                    placement.add(row['placement'])
            if event == 'task_committed':
                result = by_id[row['id']]
                if (row['stop'], row['elapsed_s']) != (result['stop'], result['elapsed_s']):
                    raise ValueError(f"teacher commit differs: {row['id']}")
                committed[row['id']] += 1
            if event == 'forward':
                forwards[row['id']].append(row)
    if set(committed) != set(by_id) or not set(forwards) <= set(by_id):
        raise ValueError('teacher forward or commit journal coverage')
    tasks, by_domain = [], defaultdict(list)
    transfer = Counter()
    eos = set(manifest['eos_ids'])
    for row in rows:
        domain = row['id'].split('-', 2)[1]
        tokens = row['output_ids']
        terminal_eos = bool(tokens and tokens[-1] in eos)
        task = dict(id=row['id'], domain=domain, status=row['status'], stop=row['stop'],
                    elapsed_s=row['elapsed_s'], output_token_ids=len(tokens),
                    terminal_eos_id=terminal_eos, tokens_without_terminal_eos=len(tokens)-terminal_eos,
                    empty_decoded_text=not row['text'].strip(),
                    observed_forward_calls=len(forwards[row['id']]))
        for step in forwards[row['id']]:
            transfer.update({key: step[key] for key in TRANSFER})
        tasks.append(task)
        by_domain[domain].append(task)
    if {domain: len(group) for domain, group in by_domain.items()} != manifest['domain_counts']:
        raise ValueError('teacher task domain coverage')
    return dict(arm='teacher', batch=1, task_timeout_seconds=manifest['task_timeout_seconds'],
                output_sha256=hashlib.sha256(output_bytes).hexdigest(),
                seal_sha256=hashlib.sha256(seal_bytes).hexdigest(), log_sha256s=hashes,
                placement=sorted(placement), startup_and_summary_events=startup, memory_peaks_bytes=peaks,
                nominal_transfer_bytes=transfer,
                transfer_excludes=sorted({step['transfer_excludes'] for steps in forwards.values() for step in steps}),
                completed_journal_events=sum(committed.values()), total=aggregate(tasks),
                domains={name: aggregate(group) for name, group in by_domain.items()}, tasks=tasks)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('output', type=Path)
    cli.add_argument('seal', type=Path)
    cli.add_argument('logs', type=Path, nargs='+')
    args = cli.parse_args()
    print(json.dumps(summarize(args.output, args.seal, args.logs), indent=2, sort_keys=True, allow_nan=False))

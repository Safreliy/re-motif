"""Bind terminal GPU checkpoints to the immutable task order before scoring."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import tempfile


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def option(job, flag):
    args = job['args']
    return args[args.index(flag) + 1]


def arm_rows(path, arm, seal):
    expected = list(zip(seal['task_ids'], seal['token_sha256s'], strict=True))
    names = [f'task-{index:05}.json' for index in range(len(expected))]
    task_files = sorted(file.name for file in path.glob('task-*.json')
                        if not file.name.endswith('.progress.json'))
    if task_files != names or len(set(seal['task_ids'])) != len(names):
        raise ValueError(f'checkpoint coverage: {arm}')
    blocks, statuses, stops = [], Counter(), Counter()
    for name, binding in zip(names, expected, strict=True):
        raw = (path / name).read_bytes()
        row = json.loads(raw)
        if (row['id'], row['token_sha256']) != binding or row['arm'] != arm:
            raise ValueError(f'checkpoint binding: {arm}/{name}')
        if raw.count(b'\n') != 1 or not raw.endswith(b'\n'):
            raise ValueError(f'checkpoint framing: {arm}/{name}')
        statuses[row['status']] += 1
        if 'stop' in row:
            stops[row['stop']] += 1
        blocks.append(raw)
    return b''.join(blocks), dict(rows=len(names), statuses=statuses, stops=stops)


def retained_prefix(results, seal, ledger):
    raw = ledger.read_bytes()
    evidence = json.loads(raw)
    path = results / evidence['arm']
    original = path / evidence['event_file']
    start = evidence.get('start_index', 0)
    prefix = seal['task_ids'][start:start + evidence['count']]
    files = evidence['files']
    if ([row['id'] for row in files] != prefix or len(files) != evidence['count']
            or sha(original.read_bytes()) != evidence['event_file_sha256']):
        raise ValueError('interrupted attempt journal binding')
    for index, row in enumerate(files, start=start):
        checkpoint = path / f'task-{index:05}.json'
        if row['index'] != index or sha(checkpoint.read_bytes()) != row['sha256']:
            raise ValueError(f'preserved checkpoint differs: {checkpoint.name}')
    original_ids = set(prefix)
    for event_file in path.glob('events-*.jsonl'):
        if event_file == original:
            continue
        for line in event_file.read_bytes().splitlines():
            event = json.loads(line)
            if event['event'] == 'task_committed' and event['id'] in original_ids:
                raise ValueError('a preserved checkpoint was generated again')
    return dict(arm=evidence['arm'], start_index=start, rows=len(files), ledger_sha256=sha(raw),
                interrupted_event_sha256=evidence['event_file_sha256'])


def recorded_commits(path, seal):
    ids = []
    logs = sorted(path.glob('events-*.jsonl'))
    for event_file in logs:
        for line in event_file.read_bytes().splitlines():
            event = json.loads(line)
            if event['event'] == 'task_committed':
                ids.append(event['id'])
    recorded = set(ids)
    if ids != [task for task in seal['task_ids'] if task in recorded]:
        raise ValueError(f'committed event order or duplicate ID: {path.name}')
    return dict(events=len(ids), logs=len(logs))


def pack(mirror, launch, seal, output, prefix_ledgers=()):
    launch_bytes, seal_bytes = launch.read_bytes(), seal.read_bytes()
    spec, task_seal = json.loads(launch_bytes), json.loads(seal_bytes)
    manifest_sha = sha(seal_bytes)
    plan = spec['plan']
    package = plan['id']
    queue, results = mirror / 'queue' / package, mirror / 'results' / package
    watchdog = json.loads((queue / 'watchdog.json').read_bytes())
    binding = json.loads((queue / 'binding.json').read_bytes())
    plan_sha = spec['files'][f'E:/MosaicXXI/inputs/{package}.json']
    if (watchdog['state'] != 'done' or watchdog['rc'] != 0
            or watchdog['plan_sha256'] != plan_sha or binding['plan_sha256'] != plan_sha
            or task_seal['protocol_sha256'] != plan['protocol_sha256']):
        raise ValueError('terminal queue or plan binding')
    snapshot = json.loads((mirror / 'snapshot-metadata.json').read_bytes())
    summary = dict(package=package, plan_sha256=plan_sha, seal_sha256=manifest_sha,
                   launch_sha256=sha(launch_bytes), snapshot_sha256=snapshot['sha256'], arms={})
    if prefix_ledgers:
        summary['retained_prefixes'] = [retained_prefix(results, task_seal, path)
                                       for path in prefix_ledgers]
    with tempfile.TemporaryDirectory(prefix=f'.{package}-', dir=output.parent) as temp:
        stage = Path(temp) / 'delivery'
        stage.mkdir()
        for job in plan['jobs']:
            arm = job['id']
            receipt = json.loads((queue / arm / 'receipt.json').read_bytes())
            identity = json.loads((results / arm / 'identity.json').read_bytes())
            recipe = identity['binding'] if arm == 'teacher' else identity['recipe']
            if (receipt['rc'] != 0 or receipt['plan_sha256'] != plan_sha
                    or receipt['script_sha256'] != job['sha256']
                    or manifest_sha != option(job, '--manifest-sha')
                    or identity['manifest'] != manifest_sha or identity['arm'] != arm
                    or recipe != task_seal['arm_recipe_sha256'][arm]):
                raise ValueError(f'finished arm binding: {arm}')
            payload, details = arm_rows(results / arm, arm, task_seal)
            if arm != 'teacher':
                details['journal_commits'] = recorded_commits(results / arm, task_seal)
            (stage / f'{arm}.jsonl').write_bytes(payload)
            summary['arms'][arm] = dict(details, sha256=sha(payload), receipt=receipt)
        raw = (json.dumps(summary, indent=2, sort_keys=True) + '\n').encode()
        (stage / 'summary.json').write_bytes(raw)
        if output.exists():
            raise FileExistsError(output)
        stage.rename(output)
    return sha(raw)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('mirror', 'launch', 'seal', 'output'):
        cli.add_argument(name, type=Path)
    cli.add_argument('--prefix-ledger', type=Path, action='append', default=[])
    args = cli.parse_args()
    print(pack(args.mirror, args.launch, args.seal, args.output, args.prefix_ledger))

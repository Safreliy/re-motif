"""Verify the DD5 diagnostic delivery and retain the compact B1 and NLL inputs."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
from shutil import copyfile
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parent))
import acceptance
import analyse
from replay_primary_integrity import pref_count, read, require
import run
import unpack_rows


PAIRS = (('shared2001', 'dp6'), ('shared2002', 'dp6'), ('shared2003', 'dp6'),
         ('shared2001', 'private2001'), ('shared2001', 'owner2001'), ('shared2001', 'frozen2001'))
TEACHER_PAIRS = tuple((arm, 'teacher') for arm in ('shared2001', 'shared2002', 'shared2003', 'dp6'))
DD5 = {arm for pair in PAIRS for arm in pair}


def index_arm(root, manifest, sha, arm, raw_sha, output, identity=None):
    unpack_rows.main(argparse.Namespace(manifest=manifest, manifest_sha=sha, raw=root / f'{arm}.jsonl',
                                       raw_sha=raw_sha, arm=arm, identity=identity,
                                       identity_sha=run.sha(identity) if identity else None, output=output))


def bundle_dd5(args):
    root = args.delivery
    evidence = root / 'evidence'
    summary = json.loads(run.read_checked(root / 'summary.json', args.summary_sha))
    manifest_path = evidence / 'diagnostics-manifest.json'
    seal = summary['seal_sha256']
    manifest = json.loads(run.read_checked(manifest_path, seal))
    prompts_path = evidence / 'diagnostics-prompts.jsonl'
    prompts = run.jsonl(run.read_checked(prompts_path, manifest['prompt_sha256']))
    plan = summary['plan_sha256']
    ids = manifest['task_ids']
    require(len(ids) == len(set(ids)) == 150 and set(summary['arms']) == DD5, 'DD5 diagnostic cohort')
    watchdog = read(evidence / 'watchdog.json')
    journal = run.jsonl((evidence / 'journal.jsonl').read_bytes())
    require(run.sha(evidence / 'run06-diagnostics-dd5-launch.json') == summary['launch_sha256']
            and read(evidence / 'binding.json')['plan_sha256'] == plan
            and watchdog['state'] == 'done' and watchdog['rc'] == 0 and watchdog['plan_sha256'] == plan
            and len(pref_count(journal, 'job_end')) == len(DD5), 'diagnostic launch and terminal watchdog')

    args.output.mkdir()
    copyfile(manifest_path, args.output / 'manifest.json')
    copyfile(args.references, args.output / 'references.jsonl')
    arms = {}
    nonrouted = set()
    with TemporaryDirectory() as work:
        indexed = Path(work)
        for arm, expected in summary['arms'].items():
            folder = evidence / arm
            identity_path = folder / 'identity.json'
            identity = read(identity_path)
            raw_sha = expected['sha256']
            receipt = read(folder / 'receipt.json')
            require(receipt == expected['receipt'] and receipt['rc'] == 0 and receipt['plan_sha256'] == plan
                    and receipt['script_sha256'] == manifest['diagnostics_sha256'], f'diagnostic receipt {arm}')
            index_arm(root, manifest_path, seal, arm, raw_sha, indexed / arm, identity_path)
            rows = run.jsonl(run.read_checked(root / f'{arm}.jsonl', raw_sha))
            require(expected['rows'] == len(rows) == 150 and [r['id'] for r in rows] == ids
                    and Counter(r['status'] for r in rows) == expected['statuses'] == {'ok': 150},
                    f'diagnostic coverage {arm}')
            events_path, = folder.glob('events-*.jsonl')
            events = run.jsonl(events_path.read_bytes())
            start, = pref_count(events, 'start')
            assembly, = pref_count(events, 'assembly')
            require(start['identity'] == identity and start['tokenizer_sha256'] == manifest['tokenizer_sha256']
                    and assembly['profile'] == 'dd5' and assembly['recipe_sha'] == identity['recipe']
                    and assembly['bank_seed'] == (None if arm == 'dp6' else int(arm[-4:])),
                    f'diagnostic CUDA assembly {arm}')
            nonrouted.add(json.dumps(assembly['nonrouted'], sort_keys=True))
            require([event['id'] for event in pref_count(events, 'task_committed')] == ids
                    and expected['journal_commits'] == {'events': 150, 'logs': 1}
                    and len(pref_count(events, 'done')) == 1, f'diagnostic commits {arm}')
            copyfile(root / f'{arm}.jsonl', args.output / f'{arm}.jsonl')
            arms[arm] = dict(raw_sha256=raw_sha, identity=identity, events_sha256=run.sha(events_path),
                             status_counts=expected['statuses'], rows=len(rows))
        require(len(nonrouted) == 1, 'diagnostic nonrouted assembly match')
        for a,b in PAIRS:
            options = argparse.Namespace(manifest=manifest_path, manifest_sha=seal, references=args.references,
                                         prompts=prompts_path, a=indexed/a, b=indexed/b, arm_a=a, arm_b=b)
            result = acceptance.diagnostics(options)
            require(result['state']=='measured', f'diagnostic pair {a}/{b}')
            run.atomic_row(args.output / f'{a}-vs-{b}.json', result)
    run.atomic_row(args.output / 'binding.json', dict(
        seal_sha256=seal, summary_sha256=args.summary_sha, plan_sha256=plan, launch_sha256=summary['launch_sha256'],
        journal_sha256=run.sha(evidence / 'journal.jsonl'), reconnect_sha256=run.sha(evidence / 'reconnected.json'),
        prompts_sha256=manifest['prompt_sha256'], prompt_lengths=[p['input_tokens'] for p in prompts], arms=arms,
    ))


def bundle_teacher(args):
    root = args.delivery
    evidence = root / 'evidence'
    summary = json.loads(run.read_checked(root / 'summary.json', args.summary_sha))
    manifest_path = evidence / 'diagnostics-manifest.json'
    seal = summary['seal_sha256']
    manifest = json.loads(run.read_checked(manifest_path, seal))
    dd5 = read(args.output / 'binding.json')
    require(seal == dd5['seal_sha256'] == run.sha(args.output / 'manifest.json'), 'teacher diagnostic seal')
    launch_path = evidence / 'run06-diagnostics-teacher-launch.json'
    launch = json.loads(run.read_checked(launch_path, summary['launch_sha256']))
    job, = launch['plan']['jobs']
    identity_path = evidence / 'teacher' / 'identity.json'
    identity = read(identity_path)
    flags = job['args']
    require(identity == dict(arm='teacher', manifest=seal, binding=flags[flags.index('--binding-sha') + 1],
                             mode='diagnostics', batch=1, pilot_rounds=0)
            and flags[0] == 'diagnostics' and flags[flags.index('--batch') + 1] == '1', 'teacher batch and mode')
    expected = summary['arms']['teacher']
    receipt = read(evidence / 'teacher' / 'receipt.json')
    watchdog = read(evidence / 'watchdog.json')
    plan = summary['plan_sha256']
    require(receipt == expected['receipt'] and receipt['rc'] == watchdog['rc'] == 0
            and watchdog['state'] == 'done' and receipt['plan_sha256'] == watchdog['plan_sha256'] == plan
            and read(evidence / 'binding.json')['plan_sha256'] == plan
            and receipt['script_sha256'] == job['sha256'] == run.sha(Path(__file__).with_name('teacher_run.py')),
            'teacher receipt and code')
    journal_path = evidence / 'journal.jsonl'
    journal = run.jsonl(journal_path.read_bytes())
    require(len(pref_count(journal, 'job_end')) == 1, 'teacher diagnostic commit receipt')
    raw_sha = expected['sha256']
    rows = run.jsonl(run.read_checked(root / 'teacher.jsonl', raw_sha))
    require(len(rows) == expected['rows'] == 150 and [r['id'] for r in rows] == manifest['task_ids']
            and Counter(r['status'] for r in rows) == expected['statuses'] == {'ok': 150}, 'teacher coverage')
    log_path = evidence / 'teacher' / 'job.log'
    log = [json.loads(line) for line in log_path.read_bytes().splitlines() if line.startswith(b'{')]
    phases = {row['event']:row for row in log if 'event' in row}
    layers = [row for row in log if 'index' in row]
    embedding, = [row for row in log if 'embedding_s' in row]
    require([row['index'] for row in layers] == list(range(40))
            and set(phases) == {'preflight','teacher_init','mixer_and_head_load','done'}, 'teacher load phases')
    require(launch['execution']['heldout_input']['prompt_sha256'] == manifest['prompt_sha256'], 'teacher prompt binding')
    with TemporaryDirectory() as work:
        indexed = Path(work)
        index_arm(root, manifest_path, seal, 'teacher', raw_sha, indexed / 'teacher', identity_path)
        for a,b in TEACHER_PAIRS:
            index_arm(args.output, manifest_path, seal, a, dd5['arms'][a]['raw_sha256'], indexed/a)
            options = argparse.Namespace(manifest=manifest_path, manifest_sha=seal, references=args.references,
                                         prompts=args.prompts, a=indexed/a, b=indexed/b, arm_a=a, arm_b=b)
            result = acceptance.diagnostics(options)
            require(result['state']=='measured', f'teacher diagnostic pair {a}/{b}')
            run.atomic_row(args.output / f'{a}-vs-{b}.json', result)
    copyfile(root / 'teacher.jsonl', args.output / 'teacher.jsonl')
    run.atomic_row(args.output / 'teacher-binding.json', dict(
        seal_sha256=seal, summary_sha256=args.summary_sha, plan_sha256=plan, launch_sha256=summary['launch_sha256'],
        journal_sha256=run.sha(journal_path), log_sha256=run.sha(log_path), runtime_sha256=job['sha256'],
        prompts_sha256=manifest['prompt_sha256'], raw_sha256=raw_sha, identity=identity, rows=len(rows),
        receipt_seconds=receipt['seconds'], phases=phases, embedding=embedding,
        layer_load_s=[row['load_s'] for row in layers],
    ))


def replay_equal(expected, actual):
    # libm implementations can differ by a few ULPs in exp/expm1.
    # Structural fields, IDs, SHA values, counts and non-floats remain exact.
    if isinstance(expected, float) and isinstance(actual, float):
        return math.isclose(expected, actual, rel_tol=1e-12, abs_tol=1e-14)
    if type(expected) != type(actual):
        return False
    if isinstance(actual, dict):
        return expected.keys() == actual.keys() and all(
            replay_equal(expected[key], value) for key, value in actual.items()
        )
    if isinstance(actual, list):
        return len(expected) == len(actual) and all(
            replay_equal(x, y) for x, y in zip(expected, actual)
        )
    return expected == actual


def verify_compact(root, pair_paths):
    manifest = root / 'manifest.json'
    references = root / 'references.jsonl'
    binding = read(root / 'binding.json')
    seal = binding['seal_sha256']
    sealed = json.loads(run.read_checked(manifest, seal))
    refs = run.jsonl(run.read_checked(references, sealed['reference_sha256']))
    require(binding['prompts_sha256'] == sealed['prompt_sha256'], 'diagnostic prompt ledger')
    pairs = [(path, read(path)) for path in pair_paths]
    arms = binding['arms'].copy()
    if any('teacher' in pair['arms'] for _, pair in pairs):
        teacher = read(root / 'teacher-binding.json')
        require(teacher['seal_sha256'] == seal and teacher['prompts_sha256'] == binding['prompts_sha256'],
                'compact teacher binding')
        arms['teacher'] = teacher
    with TemporaryDirectory() as work:
        indexed = Path(work)
        for arm in {arm for _, pair in pairs for arm in pair.get('arms', ())}:
            expected = arms[arm]
            index_arm(root, manifest, seal, arm, expected['raw_sha256'], indexed / arm)
            for idx, (ref, length) in enumerate(zip(refs, binding['prompt_lengths'], strict=True)):
                row = read(indexed / arm / f'task-{idx:05}.json')
                if ref['kind'] == 'NLL':
                    require(length - 1 == row['targets'], f'compact NLL token count {arm}/{ref["id"]}')
        for path, pair in pairs:
            a,b = pair['arms']
            options = argparse.Namespace(manifest=manifest, references=references, a=indexed/a, b=indexed/b)
            actual = analyse.diagnostics(options)
            require(pair['state'] == 'measured' and not actual['missing']
                    and all(replay_equal(pair[key], value) for key, value in actual.items()), f'diagnostic replay {path.name}')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--delivery', type=Path, required=True)
    cli.add_argument('--summary-sha', required=True)
    cli.add_argument('--references', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--teacher', action='store_true')
    cli.add_argument('--prompts', type=Path)
    args = cli.parse_args()
    if args.teacher and not args.prompts:
        cli.error('--teacher requires --prompts from the DD5 delivery')
    (bundle_teacher if args.teacher else bundle_dd5)(args)

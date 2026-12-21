"""Bind the matched RUN-06 ablations and packed-bank census to their sealed inputs."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run
from replay_primary_integrity import pref_count, read, require


ARMS = ('private2001', 'owner2001')
CENSUS_ARMS = {'frozen_2001', 'private_2001', 'owner_2001', 'shared_2001', 'shared_2002', 'shared_2003'}
CENSUS_RULE = 'distinct experts per block with abs(float32(packed coeff)) > 0.01'


def main(args):
    root = args.delivery
    evidence = root / 'evidence'
    summary = json.loads(run.read_checked(root / 'summary.json', args.summary_sha))
    seal = summary['seal_sha256']
    manifest = json.loads(run.read_checked(evidence / 'subset-manifest.json', seal))
    plan = summary['plan_sha256']
    ids = manifest['task_ids']
    require(len(ids) == len(set(ids)) == 75 and set(summary['arms']) == set(ARMS), 'mechanism cohort')
    watchdog = read(evidence / 'watchdog.json')
    journal = run.jsonl((evidence / 'journal.jsonl').read_bytes())
    require(run.sha(evidence / 'run06-mechanism-launch.json') == summary['launch_sha256']
            and read(evidence / 'binding.json')['plan_sha256'] == plan
            and watchdog['state'] == 'done' and watchdog['rc'] == 0
            and watchdog['plan_sha256'] == plan
            and len(pref_count(journal, 'job_end')) == len(ARMS), 'mechanism launch and terminal watchdog')

    primary = run.jsonl(args.primary_events.read_bytes())
    primary_assembly, = pref_count(primary, 'assembly')
    require(primary_assembly['recipe_sha'] == manifest['arm_recipe_sha256']['shared2001'], 'primary assembly')
    arm_results = {}
    for arm in ARMS:
        expected = summary['arms'][arm]
        folder = evidence / arm
        identity = read(folder / 'identity.json')
        require(identity['arm'] == arm and identity['manifest'] == seal
                and identity['recipe'] == manifest['arm_recipe_sha256'][arm], f'mechanism identity {arm}')
        receipt = read(folder / 'receipt.json')
        require(receipt == expected['receipt'] and receipt['rc'] == 0 and receipt['plan_sha256'] == plan
                and receipt['script_sha256'] == manifest['runner_sha256'], f'mechanism receipt {arm}')
        rows = run.jsonl(run.read_checked(root / f'{arm}.jsonl', expected['sha256']))
        require(len(rows) == expected['rows'] == 75 and [row['id'] for row in rows] == ids
                and all(row['arm'] == arm for row in rows)
                and [row['token_sha256'] for row in rows] == manifest['token_sha256s']
                and Counter(row['status'] for row in rows) == expected['statuses']
                and Counter(row['stop'] for row in rows) == expected['stops'], f'mechanism rows {arm}')
        path, = folder.glob('events-*.jsonl')
        events = run.jsonl(path.read_bytes())
        start, = pref_count(events, 'start')
        assembly, = pref_count(events, 'assembly')
        require(start['identity'] == identity and start['tokenizer_sha256'] == manifest['tokenizer_sha256']
                and assembly['recipe_sha'] == identity['recipe'] and assembly['bank_seed'] == 2001
                and all(assembly[key] == primary_assembly[key] for key in (
                    'profile', 'nonrouted', 'runner_sha', 'scoring_sha', 'train_layers', 'replaced_layers')),
                f'mechanism CUDA assembly {arm}')
        require([event['id'] for event in pref_count(events, 'task_committed')] == ids
                and expected['journal_commits'] == {'events': 75, 'logs': 1}
                and len(pref_count(events, 'done')) == 1, f'mechanism outcome commits {arm}')
        arm_results[arm] = dict(raw_sha256=expected['sha256'], events_sha256=run.sha(path), identity=identity,
                                stop_counts=expected['stops'], status_counts=expected['statuses'], rows=len(rows))

    structural = evidence / 'structural'
    census = json.loads(run.read_checked(structural / 'census.json', args.census_sha))
    execution = read(structural / 'execution.json')
    require(execution['result_sha256'] == args.census_sha and execution['mode'] == 'cpu'
            and execution['script_sha256'] == census['script_sha256'] and census['structural_only'] is True
            and census['rule'] == CENSUS_RULE and set(census['arms']) == CENSUS_ARMS, 'bank census binding')
    totals = {}
    for name, arm in census['arms'].items():
        layers = arm['layers']
        profile = name.replace('_', '')
        require(profile not in manifest['arm_recipe_sha256']
                or arm['recipe_sha256'] == manifest['arm_recipe_sha256'][profile], f'census recipe {name}')
        require([layer['layer'] for layer in layers] == list(range(24, 40))
                and all(layer['blocks'] == layer['zero'] + layer['one'] + layer['multi'] == 30
                        for layer in layers), f'census layers {name}')
        require(arm['total']['blocks'] == 480
                and all(sum(layer[key] for layer in layers) == total for key, total in arm['total'].items()),
                f'census totals {name}')
        totals[profile] = dict(arm['total'], recipe_sha256=arm['recipe_sha256'])

    result = dict(state='replayed', summary_sha256=args.summary_sha, seal_sha256=seal, plan_sha256=plan,
                  launch_sha256=summary['launch_sha256'], journal_sha256=run.sha(evidence / 'journal.jsonl'),
                  primary_events_sha256=run.sha(args.primary_events), nonrouted_matches_primary=True,
                  arms=arm_results, census_sha256=args.census_sha, census_rule=census['rule'], census=totals)
    run.atomic_row(args.output, result)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--delivery', type=Path, required=True)
    cli.add_argument('--summary-sha', required=True)
    cli.add_argument('--census-sha', required=True)
    cli.add_argument('--primary-events', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    main(cli.parse_args())

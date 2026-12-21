"""Verify diagnostic and speed coverage before interpreting XXI outcomes."""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import re
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyse
import run


def verified_json(path, digest):
    return json.loads(run.read_checked(path, digest))


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def diagnostics(args):
    manifest = verified_json(args.manifest, args.manifest_sha)
    if manifest.get('purpose') != 'diagnostics' or manifest.get('split') != 'held-out':
        raise ValueError('expected held-out diagnostics manifest')
    prompts = run.jsonl(run.read_checked(args.prompts, manifest['prompt_sha256']))
    references = run.jsonl(run.read_checked(args.references, manifest['reference_sha256']))
    ids = manifest['task_ids']
    if (len(ids) != len(set(ids)) or [r['id'] for r in references] != ids
        or [r['id'] for r in prompts] != ids
        or [r['token_sha256'] for r in prompts] != manifest['token_sha256s']):
        raise ValueError('diagnostics task/token roster differs from manifest')
    expected = manifest['count']
    actual = Counter((r['kind'],r['domain']) for r in references)
    if {(kind, domain): n for kind, by_domain in expected.items() for domain, n in by_domain.items()} != actual:
        raise ValueError('diagnostics domain/kind counts differ from manifest')

    coverage = {}
    seen_arms = set()
    for expected_arm, path in ((args.arm_a,args.a),(args.arm_b,args.b)):
        identity = json.loads((path/'identity.json').read_bytes())
        arm = identity['arm']
        if (arm != expected_arm or arm not in manifest['arms'] or arm in seen_arms
            or identity['manifest'] != args.manifest_sha):
            raise ValueError(f'diagnostics arm or manifest mismatch: {path}')
        seen_arms.add(arm)
        on_disk = {name.name for name in path.iterdir() if re.fullmatch(r'task-\d+\.json',name.name)}
        expected_files = {f'task-{i:05}.json' for i in range(len(ids))}
        if on_disk - expected_files:
            raise ValueError(f'unexpected or duplicate outcome filenames: {arm}')
        missing = []
        verified = Counter()
        for i, (prompt, ref) in enumerate(zip(prompts,references,strict=True)):
            if any(prompt[key] != ref[key] for key in ('id','domain','source','kind')):
                raise ValueError(f'prompt/reference mismatch for {ref["id"]}')
            target = path/f'task-{i:05}.json'
            if not target.is_file():
                missing.append(ref['id'])
                continue
            row = json.loads(target.read_bytes())
            if (row['id'],row['arm'],row['token_sha256'],row['status']) != (
                ref['id'],arm,prompt['token_sha256'],'ok'
            ):
                raise ValueError(f'diagnostics outcome binding/status mismatch: {target}')
            if ref['kind'] == 'NLL':
                inputs = prompt['input_tokens']
                if (type(inputs) is not int or not 40 <= inputs <= 256 or row['targets'] != inputs-1
                    or not finite(row['nll_sum']) or row['nll_sum'] < 0):
                    raise ValueError(f'NLL target count or loss differs from frozen token length: {target}')
            elif ref['kind'] == 'B1':
                logits = row['logits']
                if (len(logits) != 4 or not all(finite(x) for x in logits)
                    or row['pred'] != max(range(4),key=logits.__getitem__)
                    or type(ref['choice_index']) is not int or not 0 <= ref['choice_index'] < 4):
                    raise ValueError(f'B1 logits, predicted index or answer index: {target}')
            else:
                raise ValueError(f'unknown diagnostic kind: {ref["kind"]}')
            verified[f'{ref["kind"]}/{ref["domain"]}'] += 1
        coverage[arm] = dict(expected=len(ids), verified=dict(verified), missing=missing)
    if any(entry['missing'] for entry in coverage.values()):
        return dict(state='insufficient', manifest_sha256=args.manifest_sha, coverage=coverage, by_kind={})
    measured = analyse.diagnostics(args)
    return dict(state='measured', coverage=coverage, **measured)


def wddm_pair(metrics):
    for phase in ('before','after'):
        snapshot = metrics.get(phase,{}).get('wddm')
        if not isinstance(snapshot,dict) or any(
            type(snapshot.get(key)) is not int or snapshot[key] < 0 for key in ('dedicated','shared')
        ):
            return False
    return True


def speed(args):
    return speed_events(verified_json(args.plan, args.plan_sha), args.plan_sha, args.events)


def speed_events(plan, plan_sha, events):
    steps = plan['fixed_decode_steps']
    if steps != 256 or len(set(plan['lengths'])) != len(plan['lengths']):
        raise ValueError('plan is not the fixed 256-step experiment')
    roster = {}
    for case in plan['per_prefix']:
        if case['arms'] not in (
            ['shared2001','dp6','dp6','shared2001'], ['dp6','shared2001','shared2001','dp6']
        ):
            raise ValueError('speed plan is not ABBA or BAAB')
        for length in plan['lengths']:
            for slot,arm in enumerate(case['arms']):
                key = str(case['id']),length,slot
                if key in roster:
                    raise ValueError(f'duplicate speed plan slot: {key}')
                roster[key] = (arm,case['group'],case['source_sha256'],case['length_token_sha256'][str(length)])
    seen = {kind: set() for kind in ('speed_row','real_generation')}
    coverage = {key: Counter() for key in plan['lengths']}
    no_wddm = []
    memory = defaultdict(list)
    real_times = defaultdict(list)
    for path in events:
        for record in run.jsonl(path.read_bytes()):
            kind = record['event']
            if kind not in seen:
                continue
            p,m = record['prefix'],record['metrics']
            key = str(p['id']),p['context'],p['slot']
            if key not in roster or key in seen[kind]:
                raise ValueError(f'unknown or duplicate outcome: {kind}, {key}')
            expected = roster[key]
            if ((p['arm'],p['group'],p['source_sha256'],p['token_sha256']) != expected
                or p['plan_sha256'] != plan_sha):
                raise ValueError(f'uncoupled timing observation: {key}')
            seen[kind].add(key)
            tallies = coverage[p['context']]
            if kind == 'speed_row':
                values = m['step_ms']
                if (len(values) != steps or not all(finite(x) and x > 0 for x in values)
                    or len(m['tokens']) != steps+1
                    or not all(finite(m[name]) and m[name] > 0 for name in ('decode_s','decode_tps','ttft_s','prefill_s'))
                    or m['prefill_s'] > m['ttft_s']
                    or not math.isclose(m['decode_tps'],steps/m['decode_s'],rel_tol=1e-9)
                    or not math.isclose(m['p50_step_ms'],statistics.median(values),rel_tol=1e-9)
                    or not math.isclose(m['p95_step_ms'],analyse.percentile(values,.95),rel_tol=1e-9)):
                    raise ValueError(f'invalid fixed speed steps or timings: {key}')
                tallies['fixed_decode'] += 1
                if wddm_pair(m):
                    tallies['wddm_before_and_after'] += 1
                    memory[p['context'],p['arm']].extend(m[phase]['wddm'] for phase in ('before','after'))
                else:
                    no_wddm.append(key)
            else:
                ids = m['output_ids']
                eos = {248044,248046}
                if (m['status'] != 'ok' or not 1 <= len(ids) <= steps or eos.intersection(ids[:-1])
                    or (m['stop'] == 'eos' and ids[-1] not in eos)
                    or (m['stop'] == 'token_limit' and (ids[-1] in eos or len(ids) != steps))
                    or m['stop'] not in ('eos','token_limit')
                    or not all(finite(m[name]) and m[name] > 0 for name in ('elapsed_s','ttft_s','prefill_s'))
                    or not m['prefill_s'] <= m['ttft_s'] <= m['elapsed_s']):
                    raise ValueError(f'invalid real generation EOS/cap or timing: {key}')
                tallies['real_generation'] += 1
                tallies[m['stop']] += 1
                real_times[p['context'],p['arm'],m['stop']].append((m['elapsed_s'],len(ids)))
    missing = {kind: sorted(roster.keys()-observations) for kind, observations in seen.items()}
    plan['sha256'] = plan_sha
    measured = analyse.speed(plan,events)
    snapshots = [
        dict(context=length, arm=arm, observations=len(values),
             max_dedicated_bytes=max(metric['dedicated'] for metric in values),
             max_shared_bytes=max(metric['shared'] for metric in values))
        for (length,arm),values in sorted(memory.items())
    ]
    real = [
        dict(context=length, arm=arm, stop=stop, observations=len(values),
             median_elapsed_s=statistics.median(time for time,_ in values),
             median_output_tokens=statistics.median(tokens for _,tokens in values))
        for (length,arm,stop),values in sorted(real_times.items())
    ]
    return dict(**{**measured, 'state':'insufficient' if any(missing.values()) or no_wddm else 'measured'},
                plan_sha256=plan_sha, coverage={length:dict(counts) for length,counts in coverage.items()},
                missing_observations=missing, wddm_missing=no_wddm, wddm_snapshots=snapshots, real_generation=real,
                wddm_scope='Process snapshots at fixed-run boundaries; physical residency requires operator evidence.')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_subparsers(dest='mode',required=True)
    diagnostics_cli = modes.add_parser('diagnostics')
    diagnostics_cli.add_argument('--manifest',type=Path,required=True)
    diagnostics_cli.add_argument('--manifest-sha',required=True)
    diagnostics_cli.add_argument('--prompts',type=Path,required=True)
    diagnostics_cli.add_argument('--references',type=Path,required=True)
    diagnostics_cli.add_argument('--a',type=Path,required=True)
    diagnostics_cli.add_argument('--b',type=Path,required=True)
    diagnostics_cli.add_argument('--arm-a',required=True)
    diagnostics_cli.add_argument('--arm-b',required=True)
    diagnostics_cli.add_argument('--output',type=Path,required=True)
    speed_cli = modes.add_parser('speed')
    speed_cli.add_argument('--plan',type=Path,required=True)
    speed_cli.add_argument('--plan-sha',required=True)
    speed_cli.add_argument('--events',nargs='+',type=Path,required=True)
    speed_cli.add_argument('--output',type=Path,required=True)
    args = cli.parse_args()
    result = (diagnostics if args.mode == 'diagnostics' else speed)(args)
    run.atomic_row(args.output,result)

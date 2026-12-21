"""Recompute paired XXI estimates, intervals, and pilot-based capacity."""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import random
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run import atomic_row, jsonl, read_checked

DOMAINS = ('sql', 'python', 'documents')
BOOTSTRAP = 20000
SEED = 20261220


def percentile(values, proportion):
    order = sorted(values)
    position = (len(order) - 1) * proportion
    base = int(position)
    increment = order[min(base + 1, len(order) - 1)] - order[base]
    return order[base] + increment * (position - base)


def read(path):
    return json.loads(path.read_bytes())


def rows_by_id(package):
    rows = {row['id']: row for row in package['rows']}
    if len(rows) != len(package['rows']) or len(rows) + len(package['missing']) != package['expected']:
        raise ValueError(f"scored package coverage: {package['arm']}")
    if set(rows) & set(package['missing']) or len(set(package['missing'])) != len(package['missing']):
        raise ValueError('inconsistent missing task IDs')
    if any(row['arm'] != package['arm'] or row['correct'] not in (0, 1) for row in rows.values()):
        raise ValueError('scored package contains invalid arm or outcome')
    return rows


def quality(a, b, manifest=None, manifest_sha=None):
    if a['arm'] == b['arm'] or a['manifest_sha256'] != b['manifest_sha256'] or a['expected'] != b['expected']:
        raise ValueError('quality pair is not manifest-matched')
    ar, br = rows_by_id(a), rows_by_id(b)
    if manifest is not None:
        ids = manifest['task_ids']
        token_sha = dict(zip(ids, manifest['token_sha256s'], strict=True))
        if (len(ids) != len(token_sha) or len(ids) != a['expected']
            or a['manifest_sha256'] != manifest_sha
            or not {a['arm'], b['arm']} <= set(manifest['arms'])):
            raise ValueError('scored package differs from the frozen task cohort')
        for package, rows in ((a, ar), (b, br)):
            if rows.keys() | set(package['missing']) != token_sha.keys():
                raise ValueError('scored IDs differ from the frozen task cohort')
            if any(row['token_sha256'] != token_sha[key] for key, row in rows.items()):
                raise ValueError('scored tokens differ from the frozen task cohort')
    for key in ar.keys() & br.keys():
        if any(ar[key][k] != br[key][k] for k in ('source', 'domain', 'token_sha256')):
            raise ValueError(f'mismatched task: {key}')
    if a['missing'] or b['missing']:
        return dict(state='insufficient', a=a['arm'], b=b['arm'], expected=a['expected'],
                    paired=len(ar.keys() & br.keys()), a_missing=a['missing'], b_missing=b['missing'])
    if ar.keys() != br.keys():
        raise ValueError('quality pair has different task IDs')
    groups = {domain: defaultdict(list) for domain in DOMAINS}
    for key, x in ar.items():
        y = br[key]
        groups[x['domain']][x['source']].append((x['correct'], y['correct']))

    observed = {}
    strata = {}
    for domain, sources in groups.items():
        if not sources:
            return dict(state='insufficient', a=a['arm'], b=b['arm'], domain_without_pairs=domain)
        blocks = []
        for source in sorted(sources):
            values = sources[source]
            blocks.append((sum(x for x, _ in values), sum(y for _, y in values), len(values)))
        strata[domain] = blocks
        a_count, b_count, n = map(sum, zip(*blocks))
        observed[domain] = dict(tasks=n, sources=len(blocks), a_correct=a_count, b_correct=b_count,
                                a_rate=a_count/n, b_rate=b_count/n, difference=(a_count-b_count)/n,
                                a_only=sum(x > y for rows in sources.values() for x, y in rows),
                                b_only=sum(x < y for rows in sources.values() for x, y in rows))

    draws = {domain: [] for domain in (*DOMAINS, 'macro')}
    rng = random.Random(SEED)
    for _ in range(BOOTSTRAP):
        for domain, blocks in strata.items():
            terms = rng.choices(blocks, k=len(blocks))
            a_count, b_count, count = map(sum, zip(*terms))
            draws[domain].append((a_count-b_count)/count)
        draws['macro'].append(statistics.mean(draws[domain][-1] for domain in DOMAINS))
    for domain in DOMAINS:
        observed[domain]['ci95'] = [percentile(draws[domain], x) for x in (.025, .975)]
    macro = {name: statistics.mean(d[name] for d in observed.values()) for name in ('a_rate', 'b_rate', 'difference')}
    macro['ci95'] = [percentile(draws['macro'], x) for x in (.025, .975)]
    coverage_ok = all(row['sources'] >= 2 for row in observed.values())
    state = (
        'insufficient' if not coverage_ok else 'proved' if macro['ci95'][0] > 0 else 'not_confirmed'
    )
    return dict(state=state, a=a['arm'], b=b['arm'], methods=dict(replicates=BOOTSTRAP, seed=SEED),
                domains=observed, macro=macro, manifest_sha256=a['manifest_sha256'])


def pilot(args):
    scored = [read(path) for path in (args.a, args.b)]
    observed = quality(*scored)
    if 'domains' not in observed:
        raise ValueError('open pilot must contain complete paired tasks')
    estimates, model_costs = {}, {}
    for package, output in zip(scored, (args.raw_a, args.raw_b), strict=True):
        model = package['arm']
        times = {domain: [] for domain in DOMAINS}
        tasks = package['rows']
        for index, scored_row in enumerate(tasks):
            raw = read(output / f'task-{index:05}.json')
            if raw['id'] != scored_row['id'] or raw['arm'] != model or raw['token_sha256'] != scored_row['token_sha256']:
                raise ValueError('pilot raw binding')
            if raw['status'] != 'ok' or raw['elapsed_s'] <= 0:
                raise ValueError('pilot timing unavailable')
            times[scored_row['domain']].append(raw['elapsed_s'])
        model_costs[model] = {d: (max(values) if len(values) < 10 else percentile(values, .90))
                              for d, values in times.items()}
        events = [row for path in output.glob('events-*.jsonl') for row in jsonl(path.read_bytes())]
        loads = [e['duration'] for e in events if e['event'] == 'assembly']
        overhead = output/'receipt-overhead.json'
        if loads:
            load_s, method = max(loads), 'assembly events'
        elif overhead.is_file():
            load_s, method = read(overhead)['seconds'], 'successful receipt wall time minus task wall time'
        else:
            raise ValueError('pilot loading time unavailable')
        if not math.isfinite(load_s) or load_s < 0:
            raise ValueError('invalid pilot overhead')
        estimates[model] = dict(load_s_conservative=load_s, overhead_method=method,
                                task_s_conservative=model_costs[model])

    usable = max(0, (args.remaining_seconds - args.reserved_seconds
                     - sum(row['load_s_conservative'] for row in estimates.values()))*.8)
    sum_per_task = sum(sum(t.values()) for t in model_costs.values())
    n = min(args.eligible_per_domain, 100, math.floor(usable/sum_per_task))
    scenarios = {}
    for discordance_multiplier, icc in ((1.0, 0), (1.0, .25), (1.5, .25), (1.5, .50)):
        variance = 0.0
        for row in observed['domains'].values():
            # A half-count avoids zero projected variance from a small open pilot.
            discordance = (row['a_only'] + row['b_only'] + .5)/(row['tasks'] + 1)
            mean_cluster = max(1.0, n/min(args.source_families_per_domain, max(n, 1)))
            design_effect = 1 + (mean_cluster-1)*icc
            if n:
                variance += min(1.0, discordance*discordance_multiplier)*design_effect/n/9
        scenarios[f'discordance_x{discordance_multiplier}_icc{icc}'] = (1.96 + .842)*math.sqrt(variance) if n else None
    return dict(n_each_domain=n, input_remaining_s=args.remaining_seconds, reserve_s=args.reserved_seconds,
                usable_s_with_slack=usable, estimates=estimates, open_paired=observed,
                detect_at_80_percent_power=scenarios)


def speed(plan, events):
    groups = defaultdict(dict)
    for path in events:
        for record in jsonl(path.read_bytes()):
            if record['event'] != 'speed_row':
                continue
            prefix, metrics = record['prefix'], record['metrics']
            key = prefix['id'], prefix['context']
            if prefix['slot'] in groups[key]:
                raise ValueError(f'duplicate speed slot: {key}')
            groups[key][prefix['slot']] = (prefix, metrics)
    complete = {length: [] for length in plan['lengths']}
    missing = []
    summary = []
    for row in plan['per_prefix']:
        for length in plan['lengths']:
            slot_results = groups[str(row['id']), length]
            if set(slot_results) != set(range(4)):
                missing.append({'id': str(row['id']), 'length': length, 'slots': sorted(set(range(4))-set(slot_results))})
                continue
            arms = defaultdict(list)
            for slot, arm in enumerate(row['arms']):
                prefix, data = slot_results[slot]
                if (prefix['arm'] != arm or prefix['group'] != row['group']
                    or prefix['source_sha256'] != row['source_sha256']
                    or prefix['token_sha256'] != row['length_token_sha256'][str(length)]
                    or prefix['plan_sha256'] != plan['sha256']):
                    raise ValueError('speed pair mismatch')
                if len(data['tokens']) != plan['fixed_decode_steps']+1:
                    raise ValueError('incorrect decode steps')
                arms[arm].append(data)

            names = ('decode_tps', 'ttft_s', 'prefill_s', 'p50_step_ms', 'p95_step_ms')
            aggregate = {arm: {key: statistics.median(data[key] for data in inputs) for key in names}
                         for arm, inputs in arms.items()}
            a, b = [aggregate[arm] for arm in ('shared2001', 'dp6')]
            effects = {k: a[k]/b[k]-1 for k in ('decode_tps','ttft_s')}
            memory = {arm: {key: max(value['after'][key] for value in inputs)
                            for key in ('peak_allocated','peak_reserved')} for arm, inputs in arms.items()}
            complete[length].append(dict(prefix_id=row['id'], effects=effects, medians=aggregate, memory=memory))
    rng = random.Random(SEED)
    for length, groups in complete.items():
        stats = {}
        if groups:
            for key in ('decode_tps', 'ttft_s'):
                effects = [g['effects'][key] for g in groups]
                draws = [statistics.mean(rng.choices(effects, k=len(groups))) for _ in range(BOOTSTRAP)]
                stats[key] = dict(change=statistics.mean(effects), ci95=[percentile(draws, p) for p in (.025,.975)])
        summary.append(dict(length=length, complete_sources=len(groups), effects=stats, raw_blocks=groups))
    return dict(state='insufficient' if missing else 'measured', by_length=summary, missing=missing,
                methods=dict(replicates=BOOTSTRAP, seed=SEED))



def diagnostics(args):
    import hashlib
    manifest = read(args.manifest)
    if manifest.get('purpose') != 'diagnostics':
        raise ValueError('diagnostics requires a separate manifest')
    if hashlib.sha256(args.references.read_bytes()).hexdigest() != manifest['reference_sha256']:
        raise ValueError('diagnostics references SHA')
    manifest_sha = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    references = jsonl(args.references.read_bytes())
    if [row['id'] for row in references] != manifest['task_ids']:
        raise ValueError('diagnostics IDs/order differ')
    roots = (args.a, args.b)
    identities = [read(root/'identity.json') for root in roots]
    arms = [identity['arm'] for identity in identities]
    if arms[0] == arms[1] or any(identity['manifest'] != manifest_sha for identity in identities):
        raise ValueError('diagnostics model/manifest differs')
    groups = {kind: {d: defaultdict(list) for d in DOMAINS} for kind in ('B1','NLL')}
    gaps = []
    for i, (ref, token_digest) in enumerate(zip(references, manifest['token_sha256s'], strict=True)):
        paths = [root/f'task-{i:05}.json' for root in roots]
        if not all(path.exists() for path in paths):
            gaps.append(ref['id'])
            continue
        a,b = values = [read(path) for path in paths]
        if any(value['id'] != ref['id'] or value['token_sha256'] != token_digest
               or value['arm'] != arm or value['status'] != 'ok' for value, arm in zip(values,arms,strict=True)):
            raise ValueError(f"diagnostics raw binding: {ref['id']}")
        kind = ref['kind']
        if kind == 'B1':
            for value in values:
                logits = value['logits']
                if len(logits) != 4 or max(range(4),key=logits.__getitem__) != value['pred']:
                    raise ValueError('B1 argmax mismatch')
            pair = (int(a['pred']==ref['choice_index']),int(b['pred']==ref['choice_index']))
        else:
            if a['targets'] != b['targets'] or a['targets'] < 1:
                raise ValueError('NLL target count mismatch')
            pair = (a['nll_sum']/a['targets'],b['nll_sum']/b['targets'])
        groups[kind][ref['domain']][ref['source']].append(pair)
    rng = random.Random(SEED)
    methods = dict(replicates=BOOTSTRAP, seed=SEED, nll_weighting='equal documents within domain')
    summary = dict(arms=arms, manifest_sha256=manifest_sha, missing=gaps, methods=methods, by_kind={})
    for kind,domains in groups.items():
        by_domain = {}
        for domain, sources in domains.items():
            n = sum(map(len,sources.values()))
            if not n:
                continue
            blocks = []
            for key, group in sorted(sources.items()):
                x,y = map(sum,zip(*group))
                blocks.append((x,y,len(group)))
            total_a,total_b,_ = map(sum,zip(*blocks))
            transform = math.expm1 if kind=='NLL' else float
            marginal = math.exp if kind=='NLL' else float
            draws = []
            for _ in range(BOOTSTRAP):
                x,y,c = map(sum,zip(*rng.choices(blocks,k=len(blocks))))
                draws.append(transform((x-y)/c))
            by_domain[domain] = dict(tasks=n, sources=len(sources), a=marginal(total_a/n), b=marginal(total_b/n),
                                     delta=transform((total_a-total_b)/n), ci95=[percentile(draws,p) for p in (.025,.975)])
        summary['by_kind'][kind] = by_domain
    return summary

def main():
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_subparsers(dest='mode', required=True)
    paired = modes.add_parser('quality')
    planning = modes.add_parser('pilot')
    for command in (paired, planning):
        command.add_argument('--a', required=True, type=Path)
        command.add_argument('--b', required=True, type=Path)
        command.add_argument('--output', required=True, type=Path)
    paired.add_argument('--manifest', required=True, type=Path)
    paired.add_argument('--manifest-sha', required=True)
    planning.add_argument('--raw-a', required=True, type=Path)
    planning.add_argument('--raw-b', required=True, type=Path)
    planning.add_argument('--remaining-seconds', required=True, type=float)
    planning.add_argument('--reserved-seconds', required=True, type=float)
    planning.add_argument('--eligible-per-domain', required=True, type=int)
    planning.add_argument('--source-families-per-domain', required=True, type=int)
    extra = modes.add_parser('diagnostics')
    extra.add_argument('--manifest', required=True, type=Path)
    extra.add_argument('--references', required=True, type=Path)
    extra.add_argument('--a', required=True, type=Path)
    extra.add_argument('--b', required=True, type=Path)
    extra.add_argument('--output', required=True, type=Path)
    timing = modes.add_parser('speed')
    timing.add_argument('--plan', required=True, type=Path)
    timing.add_argument('--events', required=True, type=Path, nargs='+')
    timing.add_argument('--output', required=True, type=Path)
    args = cli.parse_args()
    if args.mode == 'quality':
        manifest = json.loads(read_checked(args.manifest, args.manifest_sha))
        result = quality(read(args.a), read(args.b), manifest, args.manifest_sha)
    elif args.mode == 'pilot':
        if args.source_families_per_domain <= 0 or args.eligible_per_domain <= 0:
            cli.error('pilot requires eligible tasks and sources')
        result = pilot(args)
    elif args.mode == 'diagnostics':
        result = diagnostics(args)
    else:
        import hashlib
        plan = read(args.plan)
        plan['sha256'] = hashlib.sha256(args.plan.read_bytes()).hexdigest()
        result = speed(plan, args.events)
    atomic_row(args.output, result)


if __name__ == '__main__':
    main()

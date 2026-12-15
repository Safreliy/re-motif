"""Full fixed-index crossover replay using the released plans, labels and raw ranked IDs."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import median

import numpy as np

from .bank import read
from .ce_plan import DOMAINS, review
from .confirmatory import Cohort, lock_record, threshold
from .interaction import compare_maps
from .paired import digest, rows, unique
from .registration import inspect, REFERENCES


def normal(key):
    return key.replace(chr(92), '/')


def timing(record):
    result = {}
    for path, t in record.items():
        values = np.asarray(t['samples'])
        if len(values) < 1 or np.min(values) < 0:
            raise ValueError('invalid switch times')
        np.testing.assert_allclose(np.percentile(values, [50, 95]), [t['p50'], t['p95']])
        result[normal(path)] = [t['p50'], t['p95']]
    return result


def collect(file, sequence, lock, data, split):
    doc = read(file)
    plan = read(sequence)
    if (doc['plan_sha256'] != digest(sequence) or doc['revision'] != lock['model_revision']
            or doc['split'] != split or doc['index'] != 'fixed' or doc['args']['batch'] != 64):
        raise ValueError('unexpected experiment')
    if split == 'test':
        for key, hash_ in doc['code'].items():
            if lock['files']['mosaic8/train/' + key] != hash_:
                raise ValueError('changed train code ' + key)
    groups = {}
    for d in DOMAINS:
        info = {normal(k): v for k, v in doc['data'][d].items()}
        q = f'data/{d}/' + ('test.labeled.jsonl' if split == 'test' else 'dev.jsonl')
        corpus = f'data/{d}/docs.jsonl'
        index = f'cache/{d}/docs.npy'
        qpath = data / d / Path(q).name
        docs = data / d / 'docs.jsonl'
        if info[index] != lock['files'][index] or info[corpus] != lock['files'][corpus]:
            raise ValueError('modified corpus or index')
        if digest(qpath) != info[q] or digest(docs) != info[corpus]:
            raise ValueError('different local judgments or corpus')
        if split == 'dev' and digest(qpath) != lock['files'][q]:
            raise ValueError('unexpected dev questions')
        groups[d] = Cohort(d, unique(rows(qpath)), {row['page'] for row in rows(docs)}, digest(qpath))
    ordered = sorted(doc['runs'].items(), key=lambda item: int(item[0].split('.')[0]))
    previous, returns, metadata = {}, [], defaultdict(dict)
    for i, (name, (key, run)) in enumerate(zip([None, *plan['sequence'], None], ordered, strict=True)):
        if int(key.split('.')[0]) != i or normal(run.get('path') or '') != (name or ''):
            raise ValueError(f'wrong call order at {key}')
        variant = run.get('variant') or 'ce_base'
        if name:
            card = plan['paths'][name]
            if (card['variant'], card['seed'], card['sha256'], card['domain'], card['bytes']) != (
                    variant, run['seed'], run['map_sha256'], run['map_domain'], run['bytes']):
                raise ValueError('unexpected training artifact ' + name)
        stamp = {}
        for d in DOMAINS:
            r = run['results'][d]
            stamp[d] = (r['ranks_sha256'], r['embeddings_sha256'])
            if digest(file.parent / r['ranks']) != r['ranks_sha256']:
                raise ValueError('rank hash mismatch')
            if split == 'dev' and name and d == 'fiqa' and 'expected_fiqa_dev_sha256' in card:
                if card['expected_fiqa_dev_sha256'] != r['ranks_sha256']:
                    raise ValueError('Q2 validation changed')
        if bool(run['return_step']) != (name in previous):
            raise ValueError('misidentified return')
        if name in previous:
            if stamp != previous[name]:
                raise ValueError('return did not restore embeddings or ranks')
            returns.append(key)
        else:
            previous[name] = stamp
            metadata[variant][run['seed']] = run
    switches = timing(doc['warm_switch_ms'])
    if set(switches) != set(plan['paths']):
        raise ValueError('missing switch measurements')
    for d, cohort in groups.items():
        for key, seeds in metadata.items():
            by_seed = {s: r['results'][d] for s, r in seeds.items()}
            paths = {s: file.parent / r['ranks'] for s, r in by_seed.items()}
            hashes = {s: r['ranks_sha256'] for s, r in by_seed.items()}
            cohort.add(key, paths, lock['files'][f'cache/{d}/docs.npy'], hashes)
            actual = cohort.scores[key].mean(axis=1)
            recorded = [[r['ndcg10'], r['recall50']] for _, r in sorted(by_seed.items())]
            np.testing.assert_allclose(actual, recorded, atol=1e-8)
    return groups, returns, switches


def results(groups, primary, selection):
    variants = {v['id']: v for v in selection['variants']}
    result = dict(gates={}, interactions={}, domains={})
    labels = {d: x.questions for d, x in groups.items()}
    for key in ('both_contrast', 'random_gain_contrast'):
        scores = {target: {source: g.scores[f'ce_{source}5r_{key}'] for source in DOMAINS}
                  for target, g in groups.items()}
        result['interactions'][key] = compare_maps(labels, scores)
    for domain, other in (DOMAINS, DOMAINS[::-1]):
        g, outside = groups[domain], groups[other]
        winner, lora = (primary[domain][k] for k in ('address', 'lora'))
        own = winner['id']
        control = lora['id']
        other_map = primary[other]['address']['id']
        base = 'ce_base'
        result['gates'][domain] = threshold(g.diff(own, base), g.diff(own, control),
                                           outside.diff(own, base), winner['bytes'], lora['bytes'])
        g.diff(own, other_map)
        for name, plan in variants.items():
            if name != base and f'{name} vs {base}' not in g.cache:
                g.diff(name, base)
            if plan['role'] == 'matched_control' and plan['map_domain'] == domain:
                g.diff(own, name)
        for stem in ('both_contrast', 'random_gain_contrast'):
            g.diff(f'ce_{domain}5r_{stem}', f'ce_{other}5r_{stem}')
        g.diff(f'ce_{domain}5r_both_contrast', f'ce_{domain}5r_random_gain_contrast')
        for name in ('independent', 'lora'):
            g.diff(f'ce_{domain}9_paired', f'ce_{domain}9_{name}')
        if domain == 'fiqa':
            for name in ('lora','axes_only'):
                g.diff(f'ce_fiqa6r_{name}_q2', f'ce_fiqa6r_{name}')
            g.diff('ce_fiqa6r_axes_only_q2', 'ce_fiqa6r_lora_q2')
    result['domains'] = {d: g.export() for d, g in groups.items()}
    return result


def run(args):
    lock = lock_record(args.lock, args.published_sha)
    if args.split == 'test':
        inspect(lock, read(REFERENCES))
    audited = review(args.plans, read(args.inventory), lock)
    groups, restored, timing_by_file = collect(args.swap, args.plans / 'ce_sequence.json',
                                              lock, args.data, args.split)
    selection = read(args.plans / 'ce_selection.json')
    output = results(groups, audited['primary'], selection)
    switches = {domain: [median(timing_by_file[p][i] for p in roles['address']['maps'])
                         for i in (0, 1)] for domain, roles in audited['primary'].items()}
    output.update(returns=restored, split=args.split, lock_sha256=args.published_sha, plan=audited,
                  swap_sha256=digest(args.swap), primary_switch_ms=switches)
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('lock', 'plans', 'inventory', 'data', 'swap', 'output'):
        parser.add_argument(key, type=Path)
    parser.add_argument('--split', choices=['dev', 'test'], default='dev')
    parser.add_argument('--published-sha', required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args), ensure_ascii=False, indent=2), encoding='utf8')

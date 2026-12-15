"""Paired query-only versus rebuilt retrieval with the same query encoder."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

from .bank import read
from .domains import check
from .paired import rows, digest, unique, slices
from .registration import REFERENCES
from .telemetry import series, integrate
from .speed import expect


def job_energy(directory):
    measurements = series(directory / 'power.csv', 3)
    summary = {}
    for rec in rows(directory / 'energy_reindex.jsonl'):
        name = rec['command'][rec['command'].index('--map') + 1]
        if rec['exit_code'] != 0 or name in summary:
            raise ValueError('invalid rebuild telemetry')
        result = integrate(measurements, rec['start'], rec['end'])
        expect(result['joules'], rec['joules'], name)
        summary[name] = result
    return summary


def paired(directory, data, split='dev', lock=None, swap=None, drift=None):
    if split == 'test' and not (lock and swap):
        raise ValueError('official rebuild requires a validated lock and swap')
    plans = read(REFERENCES)
    meta = {}
    if swap:
        for run in read(swap)['runs'].values():
            if run.get('path'):
                meta[run['path'].replace(chr(92), '/')] = run
    watts = job_energy(directory) if (directory / 'energy_reindex.jsonl').exists() else {}
    groups = defaultdict(dict)
    if split == 'test':
        for rec in rows(directory / 'rebuild/energy.jsonl'):
            command = rec['command']
            name = command[command.index('--map') + 1]
            if rec['exit_code'] or name in watts or command[command.index('--splits') + 1] != split:
                raise ValueError('invalid rebuild process')
            expect(rec['watts'] * rec['seconds'], rec['joules'], name)
            watts[name] = rec
    for path in directory.rglob(f'*.{split}.*.indexes.*.json'):
        entry = read(path)
        d, seed = entry['domain'], entry['seed']
        name = entry['map_path'].replace(chr(92), '/')
        key = name.rsplit('.', 2)[0]
        if d != entry['map_domain'] or entry['batch'] != 64 or entry['query_limit'] != 96:
            raise ValueError('incorrect domain or batch ' + name)
        if seed in groups[key]:
            raise ValueError('duplicate seed')
        if swap and (meta[name]['map_sha256'] != entry['map_sha256']
                     or meta[name]['results'][d]['ranks_sha256'] != entry['fixed_sha256']):
            raise ValueError('fixed-index path mismatch ' + name)
        if lock and lock['files'][name] != entry['map_sha256']:
            raise ValueError('map artifact changed')
        if entry['baseline']['sha256'] != plans['indexes'][f'cache/{d}/docs.npy']:
            raise ValueError('baseline index mismatch')
        if entry['docs_sha256'] != plans['data'][f'data/{d}/docs.jsonl']:
            raise ValueError('corpus changed')
        if entry['baseline']['config'] != entry['rebuilt']['config']:
            raise ValueError('different document orders or limits')
        groups[key][seed] = (path, entry, name)
    if split == 'test':
        names = {v[2] for group in groups.values() for v in group.values()}
        if len(groups) != 4 or names != set(watts):
            raise ValueError('incomplete reindex runs')
    if not groups:
        raise ValueError('no matching rebuild')
    out = {}
    for key, files in groups.items():
        if sorted(files) != [81,82,83]:
            raise ValueError('missing seed ' + key)
        d = files[81][1]['domain']
        queries = data / d / ('dev.jsonl' if split == 'dev' else 'test.labeled.jsonl')
        labels = unique(rows(queries))
        scores = defaultdict(list)
        costs = []
        for seed, (path, item, name) in sorted(files.items()):
            if digest(queries) != item['queries_sha256']:
                raise ValueError('different questions')
            for label in ('fixed','reindex'):
                ranks = path.with_name(path.name.replace('.indexes.', f'.{label}.') + 'l')
                if digest(ranks) != item[label + '_sha256']:
                    raise ValueError('altered rank data')
                scores[label].append(check(labels, ranks, item[label + '_metrics']))
            build = item['rebuilt']
            costs.append(dict(elapsed=build['elapsed'], bytes=build['size'], peak=build['peak'],
                              resumed=build['resumed'], sha256=build['sha256'], energy=watts.get(name)))
            if drift:
                folder = drift / 'drift' / (item['method'] + str(seed))
                spec = read(folder / 'drift.json')
                if spec['map_sha256'] != item['map_sha256']:
                    raise ValueError('mismatched factorial study')
                for tag, result in spec['runs'].items():
                    f = folder / (tag + '.jsonl')
                    if digest(f) != result['sha256']:
                        raise ValueError('altered drift file')
                    if tag in ('query_only', 'both'):
                        reference = 'fixed' if tag == 'query_only' else 'reindex'
                        if result['sha256'] != item[reference + '_sha256']:
                            raise ValueError('different reference predictions')
                    else:
                        scores[tag].append(check(labels, f, result))
        out[key] = dict(costs=costs, effect=slices(d, labels, scores['fixed'], scores['reindex']))
        if drift:
            out[key]['versus_base'] = {tag:slices(d,labels,scores['base'],values)['all']
                                       for tag, values in scores.items() if tag != 'base'}
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('data', type=Path)
    parser.add_argument('--swap', type=Path)
    parser.add_argument('--drift', type=Path)
    print(json.dumps(paired(**vars(parser.parse_args())), indent=2))

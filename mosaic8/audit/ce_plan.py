"""Cross-check C/E selection, references, domains, returns, and locked map schedules."""
from collections import Counter
import argparse
from pathlib import Path
import json
import math
from statistics import mean, stdev

from .bank import read
from .paired import digest
from .registration import REFERENCES

SEEDS = (81, 82, 83)
DOMAINS = ('pg', 'fiqa')


def review(folder, q2, lock=None):
    references = read(REFERENCES)
    path = folder / 'ce_sequence.json'
    selection, plan = read(folder / 'ce_selection.json'), read(path)
    sequence, files = plan['sequence'], plan['paths']
    if selection['sequence_sha256'] != digest(path):
        raise ValueError('sequence digest mismatch')
    if set(files) != set(sequence) or tuple(plan['seeds']) != SEEDS:
        raise ValueError('missing maps or seeds')
    if lock and lock['files']['mosaic8/train/plans/ce_sequence.json'] != digest(path):
        raise ValueError('sequence not locked')
    variants = {v['id']: v for v in selection['variants']}
    if len(variants) != len(selection['variants']):
        raise ValueError('duplicate C/E variant')
    for domain in DOMAINS:
        required = dict(docs=references['data'][f'data/{domain}/docs.jsonl'],
                        dev=references['data'][f'data/{domain}/dev.jsonl'],
                        index=references['indexes'][f'cache/{domain}/docs.npy'])
        if plan['datasets'][domain] != required:
            raise ValueError('changed data')
    for name, expected in references['matched'].items():
        if files[name]['sha256'] != expected:
            raise ValueError('changed matched map')
    for name, doc in q2['files'].items():
        if (files[name]['sha256'], files[name]['bytes']) != (doc['sha256'], doc['file_bytes']):
            raise ValueError('changed packed artifact')
    counted = Counter()
    for name, meta in files.items():
        entry = variants[meta['variant']]
        seed = meta['seed']
        if (entry['role'] != meta['selection_role'] or entry['map_domain'] != meta['domain']
                or set(entry['domains']) != set(DOMAINS) or tuple(entry['seeds']) != SEEDS):
            raise ValueError('changed variant settings ' + name)
        if name not in entry['inputs'] or entry['sha256'][name] != meta['sha256']:
            raise ValueError('inconsistent file identifiers ' + name)
        if lock and lock['files'][name] != meta['sha256']:
            raise ValueError('changed locked file ' + name)
        if entry['bytes'][SEEDS.index(seed)] != meta['bytes'] or meta['bytes'] <= 0:
            raise ValueError('file size mismatch ' + name)
        counted[(meta['variant'], seed)] += 1
    expected = {(name, s) for name in variants if name != 'ce_base' for s in SEEDS}
    if counted != Counter(expected):
        raise ValueError('incomplete or duplicated seed')
    answer = {}
    for domain in DOMAINS:
        answer[domain] = result = {}
        for role, rank in [('address','primary'), ('lora','lora_control')]:
            winner, = [v for v in variants.values() if v.get('map_domain') == domain and v['role'] == rank]
            record = selection['primary'][domain][role]
            if tuple(r['seed'] for r in record['maps']) != SEEDS:
                raise ValueError('unpaired seed')
            paths = []
            for r in record['maps']:
                paths.append(r['path'])
                meta = files[r['path']]
                if (meta['variant'] != winner['id'] or
                        any(r[key] != meta[key] for key in ('sha256', 'seed', 'bytes'))):
                    raise ValueError('primary file mismatch')
            for key in ('ndcg10', 'recall50', 'bytes'):
                values = [r[key] for r in record['maps']]
                if not math.isclose(mean(values), record[key], abs_tol=1e-12):
                    raise ValueError(f'inconsistent {key} for {winner["id"]}')
                if key == 'ndcg10' and not math.isclose(stdev(values), record['sd_ndcg10'], abs_tol=1e-12):
                    raise ValueError('incorrect seed dispersion')
            result[role] = dict(id=winner['id'], maps=paths, ndcg10=record['ndcg10'], recall50=record['recall50'],
                                sd_ndcg10=record['sd_ndcg10'], bytes=record['bytes'])
    cycles = set(zip(sequence, sequence[1:], sequence[2:]))
    for i, seed in enumerate(SEEDS):
        for pg, fiqa in [(answer['pg']['address']['maps'][i], answer['fiqa']['address']['maps'][i]),
                         *[(f'ce/pg5r/{stem}.{seed}.pt', f'ce/fiqa5r/{stem}.{seed}.pt')
                           for stem in ('both_contrast', 'random_gain_contrast')]]:
            if (pg, fiqa, pg) not in cycles:
                raise ValueError('missing return to PG')
    return dict(primary=answer, files=len(files), steps=len(sequence), variants=len(variants),
                selection_sha256=digest(folder / 'ce_selection.json'), sequence_sha256=digest(path))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('plans', type=Path)
    parser.add_argument('q2_inventory', type=Path)
    args = parser.parse_args()
    print(json.dumps(review(args.plans, read(args.q2_inventory)), indent=2))

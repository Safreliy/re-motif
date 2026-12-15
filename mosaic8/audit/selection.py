"""Cross-check the complete pre-lock C/E search, independently of the GPU selector."""
import argparse
import csv
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean, stdev
import tarfile

from .bank import read
from .paired import digest, replay, rows, unique
from .registration import REFERENCES

ADDRESSES = {'address','axes','private','both','cross_gain','cross_private','mixed','micro','cross','paired'}
LORA = {'lora','lora1'}


def check(a, b, name):
    if not math.isclose(float(a), float(b), abs_tol=1e-10, rel_tol=1e-10):
        raise ValueError(f'{name} {a} vs {b}')


def source_files(root, records, data):
    groups = defaultdict(dict)
    for r in records:
        for kind in ('map', 'rank', 'summary'):
            files = groups[r[kind + '_archive']]
            key = r[kind + '_path']
            if key in files and files[key][kind + '_sha256'] != r[kind + '_sha256']:
                raise ValueError('inconsistent SHA256 ' + key)
            files[key] = r
    labels = {d: unique(rows(data / d / 'dev.jsonl')) for d in ('pg', 'fiqa')}
    pages = {d: {r['page'] for r in rows(data / d / 'docs.jsonl')} for d in labels}
    n = Counter()
    for archive, files in sorted(groups.items()):
        with tarfile.open(root / archive, mode='r|gz') as source:
            for member in source:
                if member.name not in files:
                    continue
                r = files.pop(member.name)
                kind, = [k for k in ('map','rank','summary') if r[k + '_path'] == member.name]
                content = source.extractfile(member).read()
                if sha256(content).hexdigest() != r[kind + '_sha256']:
                    raise ValueError('digest mismatch ' + member.name)
                n[kind] += 1
                if kind == 'rank':
                    d = r['domain']
                    predictions = unique(map(json.loads, content.splitlines()))
                    scores = replay(labels[d], predictions, pages[d])
                    n['examples'] += len(scores)
                    for col, val in zip(('ndcg10','recall50'), scores.mean(0)):
                        check(val, r[col], member.name)
                elif kind == 'map':
                    check(len(content), r['map_bytes'], member.name)
                else:
                    experiment = json.loads(content)
                    for record in records:
                        if record['summary_path'] != member.name:
                            continue
                        tag = Path(record['map_path']).stem
                        meta = experiment['runs'][tag]
                        if (meta['map_sha256'],meta['method']) != (record['map_sha256'],record['method']):
                            raise ValueError('invalid identity ' + tag)
                        check(meta['train_seconds'], record['train_s'], tag)
        if files:
            raise ValueError('missing files ' + str(list(files)[:3]))
    return dict(archives=len(groups), **n)


def verify(table, report, archive_dir=None, data=None):
    with table.open(encoding='utf-8-sig') as stream:
        records = list(csv.DictReader(stream))
    grouped = defaultdict(dict)
    selection = read(report)
    anchors = read(REFERENCES)
    for r in records:
        run = grouped[r['map_path'].rsplit('.', 2)[0]]
        seed = int(r['seed'])
        if seed in run:
            raise ValueError('duplicate training result')
        run[seed] = r
    eligible = {k for k, v in grouped.items() if set(v) == {81,82,83} and k.startswith('ce/')}
    pool = defaultdict(list)
    for item in selection['dev']:
        key = item['run'] + '/' + item['stem']
        eligible.remove(key)
        entries = grouped[key]
        d = item['domain']
        triple = [anchors['data'][f'data/{d}/{f}.jsonl'] for f in ('docs','dev')]
        triple.append(anchors['indexes'][f'cache/{d}/docs.npy'])
        if triple != item['eval_sha256']:
            raise ValueError('mismatched validation setting ' + key)
        for rec in item['maps']:
            raw = entries[rec['seed']]
            if (raw['map_sha256'],raw['map_path'],raw['summary_sha256'],raw['method'],raw['domain']) != (
                    rec['sha256'],rec['path'],item['summary_sha256'],item['method'],d):
                raise ValueError('mismatched record ' + key)
            for metric in ('ndcg10','recall50'):
                check(raw[metric],rec[metric],key)
        for field, col in (('ndcg10','ndcg10'),('recall50','recall50'),
                           ('map_bytes','bytes'),('train_s','mean_seconds')):
            check(mean(float(r[field]) for r in entries.values()), item[col], col)
        check(stdev(float(r['ndcg10']) for r in entries.values()),item['sd_ndcg10'],key)
        role = 'address' if item['method'] in ADDRESSES else 'lora' if item['method'] in LORA else 'control'
        if item['role'] != role:
            raise ValueError('unexpected role ' + key)
        if item['base'] == 'BGE':
            pool[d,role].append(item)
    if eligible:
        raise ValueError('omitted 3-seed result ' + str(sorted(eligible)))
    verified = {}
    for d in ('pg','fiqa'):
        picked = {}
        for role in ('address','lora','control','exploratory_quarter'):
            if role == 'exploratory_quarter':
                choices = [r for r in pool[d,'address'] if 4*r['bytes'] <= picked['lora']['bytes']]
            else:
                choices = pool[d,role]
            best = min(choices, key=lambda x:(-x['ndcg10'],-x['recall50'],x['bytes'],x['run'],x['stem']))
            if selection['selection'][d][role] != best:
                raise ValueError('different winner ' + d + ' ' + role)
            picked[role] = {k:best[k] for k in ('run','stem','bytes','steps','n_train','ndcg10','recall50','sd_ndcg10')}
            picked[role]['choices'] = len(choices)
        cohort = [r for r in records if r['domain'] == d]
        verified[d] = dict(selection=picked, maps=len(cohort),
                           train_seconds=sum(float(r['train_s']) for r in cohort))
    if archive_dir:
        verified['replay'] = source_files(archive_dir, records, data)
    return dict(map_count=len(records), runs=len(set(r['run'] for r in records)),
                triplets=len(selection['dev']), report=digest(report), table=digest(table), **verified)


def costs(events, last='71b1'):
    """Cumulative process intervals through the dev selection. Includes setup and eval."""
    pending, totals = {}, defaultdict(lambda: dict(jobs=0, seconds=0., failed=0, failed_s=0.))
    for event in rows(events):
        job = event.get('job')
        if 'pid' in event:
            pending[job] = event
        if 'result' not in event:
            continue
        start = pending.pop(job)
        args = start['args']
        if args[0] == '-m' and args[1].startswith(('mosaic8.train','mosaic8.bank')):
            row = totals[args[1].replace('mosaic8.', '')]
            if event['result']:
                row['failed'] += 1
                row['failed_s'] += event['time'] - start['time']
            else:
                row['jobs'] += 1
                row['seconds'] += event['time'] - start['time']
        if job == last:
            return dict(through=job, programs=dict(totals))
    raise ValueError('missing selection job')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('table','report'):
        parser.add_argument(key, type=Path)
    parser.add_argument('--archive-dir', type=Path)
    parser.add_argument('--data', type=Path)
    parser.add_argument('--events', type=Path)
    options = vars(parser.parse_args())
    events = options.pop('events')
    result = verify(**options)
    if events:
        result['elapsed'] = costs(events)
    print(json.dumps(result, indent=2))

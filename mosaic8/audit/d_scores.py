"""Verify the D screen, paired execution plan and fixed-index comparisons."""
import argparse
from hashlib import sha256
import gzip
import json
from pathlib import Path
import numpy as np

from .bank import read
from .domains import check
from .paired import digest, unique, rows, slices
from .registration import REFERENCES
from .speed import expect

DOMAINS = ('pg','fiqa')


def verify_plan(plan, lock=None):
    if plan['threshold_reference'] != 'fp16' or plan['threshold_mean_delta_ndcg10'] != -.01:
        raise ValueError('D reference changed')
    eligible = {}
    screens = {(name, k): v for name in ('d8a','d8b')
               for k, v in read(REFERENCES.parent / (name + '.json')).items()}
    for item in plan['screen']:
        key = item['name']
        stats = screens.pop((item['series'],key))
        expect(stats['candidate']['qps'], item['median_qps'], 'throughput')
        for d in DOMAINS:
            expect(stats[d]['ndcg10']['delta'], item['delta_ndcg10'][d], d)
        passed = all(stats[d]['ndcg10']['delta'] >= -.01 for d in DOMAINS)
        if passed != item['eligible']:
            raise ValueError('inconsistent threshold')
        if passed:
            eligible[key] = item['median_qps']
    if screens or max(eligible,key=eligible.get) != plan['primary']:
        raise ValueError('screen incomplete or wrong D primary')
    configs = {v['id']:v for v in plan['variants']}
    if [k for k,v in configs.items() if v['role'] == 'primary'] != [plan['primary']]:
        raise ValueError('D must have exactly one primary')
    pairs, records, known = [], {}, {}
    for name, v in configs.items():
        if set(v['domains']) != set(DOMAINS) or v['seeds'] not in ([17],[17,18,19]):
            raise ValueError('unexpected D seed or domain')
        if v['seeds'] != [r['seed'] for r in v['records']]:
            raise ValueError('records do not match seeds')
        if name != 'fp16':
            pairs.extend((name,control) for control in [v['comparison'],*v.get('additional_comparisons',[])])
        if name.endswith('_D'):
            if {v['comparison'], *v['additional_comparisons']} != {'fp16',name[:-2],plan['primary']}:
                raise ValueError('missing combined comparator')
        for r in v['records']:
            if r['tag'] in records:
                raise ValueError('duplicate D tag')
            records[r['tag']] = r
            for field in ('map','mask'):
                if field not in r:
                    continue
                f, h = r[field], r[field+'_sha256']
                if f not in v['inputs'] or known.setdefault(f,h) != h or (lock and lock['files'][f] != h):
                    raise ValueError('unbound map or mask ' + f)
            if 'map' in r and r['map_seed'] != r['seed'] + 64:
                raise ValueError('wrong pairing')
    return configs, pairs, known


def replay_d(plan_path, data, root, replay=None, split='dev', lock=None, reported=None):
    if split == 'test' and (not lock or not replay):
        raise ValueError('test requires official lock and replay')
    plan = read(plan_path)
    configs, pairs, bound = verify_plan(plan,lock)
    anchors = read(REFERENCES)
    reference = read(replay) if replay else {}
    if replay and (reference['plan_sha256'] != digest(plan_path) or reference['split'] != split):
        raise ValueError('unexpected D replay')
    labels, hashes = {}, {}
    for d in DOMAINS:
        path = data / d / ('test.labeled.jsonl' if split == 'test' else 'dev.jsonl')
        labels[d], hashes[d] = unique(rows(path)), digest(path)
    coverage = {}
    scores = {d:{} for d in DOMAINS}
    for k,v in configs.items():
        for d in DOMAINS:
            values = []
            for r in v['records']:
                tag = r['tag']
                if replay:
                    info = reference['runs'][tag]['fixed'][f'{d}.{split}']
                    file = root / f'{tag}.{d}.{split}.ranks.jsonl'
                else:
                    info = r['expected_dev'][d]
                    source = root / r['source']
                    file = source.with_name(source.stem + f'.{d}.dev.ranks.jsonl')
                legacy = not replay and r['source'].startswith('d3/') and 'max_length' not in info
                if info['queries_sha256'] != hashes[d] or (not legacy and info['max_length'] != 96):
                    raise ValueError('changed D query cohort')
                if (info['docs_sha256'] != anchors['data'][f'data/{d}/docs.jsonl']
                        or info['index_sha256'] != anchors['indexes'][f'cache/{d}/docs.npy']):
                    raise ValueError('changed D corpus or index')
                if not file.exists():
                    file = Path(str(file)+'.gz')
                    with gzip.open(file) as stream:
                        expected = sha256(stream.read()).hexdigest()
                else:
                    expected = digest(file)
                if info['ranks_sha256'] != expected:
                    raise ValueError('rank file mismatch ' + str(file))
                values.append(check(labels[d],file,info))
                coverage[file.name + ':' + tag] = expected
            scores[d][k] = np.array(values)
    comparisons = {}
    reported = {(x['candidate'],x['reference']):x for x in read(reported)} if reported else {}
    for k, ref in pairs:
        point = {}
        for d in DOMAINS:
            result = slices(d, labels[d], scores[d][ref], scores[d][k])
            if reported:
                target = reported[k,ref]['quality'][f'{d}.{split}']
                for m in ('ndcg10','recall50'):
                    expect(result['all'][m]['delta'], target[m]['delta'], m)
                    np.testing.assert_allclose(result['all'][m]['ci95'], target[m]['ci95'], atol=1e-9)
            point[d] = result['all'] if split == 'dev' else result
        comparisons[f'{k} vs {ref}'] = point
    return dict(plan_sha256=digest(plan_path), primary=plan['primary'], split=split, bound=len(bound),
                ranks=len(coverage), comparisons=comparisons)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('plan_path','data','root'):
        parser.add_argument(key, type=Path)
    parser.add_argument('--reported', type=Path)
    print(json.dumps(replay_d(**vars(parser.parse_args())), indent=2))

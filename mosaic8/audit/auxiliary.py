"""Reconstruct RRF from the two raw top-50 lists and check each paired contrast."""
import numpy as np
from .bank import read
from .confirmatory import Cohort
from .paired import digest, rows, unique


def verify_fusion(dense, bm25, fused, cfg):
    a, b, c = (unique(rows(path)) for path in (dense, bm25, fused))
    if not a.keys() == b.keys() == c.keys():
        raise ValueError('unaligned fusion')
    for q in a:
        left, right = a[q], b[q]
        k, depth = cfg['k'], cfg['depth']
        weights = dict(zip(left['ranked'][:depth], [1 / (k+i+1) for i in range(depth)], strict=True))
        for i, page in enumerate(right['ranked'][:depth]):
            if right['scores'][i] > 0:
                weights[page] = weights.get(page, 0.) + cfg['weight'] / (k+i+1)
        reference = sorted(weights, key=weights.__getitem__, reverse=True)[:depth]
        if c[q]['ranked'] != reference:
            raise ValueError('incorrect RRF ' + q)
        np.testing.assert_allclose(c[q]['scores'], [weights[key] for key in reference], atol=1e-12, rtol=0)


def inspect_aux(aux, post, data, swap, lock, split):
    summary = read(aux / 'summary.json')
    source = read(swap / 'swap.json')
    expected = {r['id']:r for r in lock['variants']}
    if summary['split'] != split or summary['swap_sha256'] != digest(swap / 'swap.json'):
        raise ValueError('unexpected reference run')
    if summary['selection_sha256'] != lock['files']['mosaic8/search/search_selection.json']:
        raise ValueError('wrong search selection')
    result = {}
    for domain in ('pg', 'fiqa'):
        stem = f'{domain}.{split}'
        q = data / domain / ('dev.jsonl' if split=='dev' else 'test.labeled.jsonl')
        corpus = data / domain / 'docs.jsonl'
        index = lock['files'][f'cache/{domain}/docs.npy']
        ctrl = read(post / (stem+'.json'))
        if (not ctrl['exact_return'] or ctrl['index'] != index or ctrl['queries'] != digest(q)
                or lock['files'][f'data/{domain}/docs.jsonl'] != digest(corpus)):
            raise ValueError('post-CLS metadata mismatch')
        cohort = Cohort(domain, unique(rows(q)), {r['page'] for r in rows(corpus)}, digest(q))
        lexical = aux / (stem+'.bm25.jsonl')
        cohort.add('bm25',{0:lexical},index)
        dense, fused = {}, {}
        for run in source['runs'].values():
            if run['return_step']:
                continue
            if run['role'] == 'base':
                seed = 0
            elif run['map_domain'] == domain and 'address' in run['roles']:
                seed = run['seed']
            else:
                continue
            meta = run['results'][domain]
            path = swap / meta['ranks']
            if digest(path) != meta['ranks_sha256'] or seed in dense:
                raise ValueError('dense checksum or seed')
            dense[seed] = path
            fused[seed] = aux / f'{stem}.{seed or "base"}.rrf.jsonl'
            verify_fusion(path, lexical, fused[seed], expected['hybrid_'+domain])
        if set(dense) != {0,81,82,83}:
            raise ValueError('unexpected seeds')
        if digest(dense[0]) != ctrl['runs']['base']['ranks_sha256']:
            raise ValueError('different clean BGE')
        for base, trained, batch in [('bge','maps',dense),('rrf','rrf_maps',fused)]:
            cohort.add(base,{0:batch.pop(0)},index)
            cohort.add(trained,batch,index)
        tests = dict(bm25=('bm25','bge'), rrf=('rrf','bge'), rrf_maps=('rrf_maps','maps'),
                     maps_with_rrf=('rrf_maps','rrf'), ridge_own_vs_foreign=('own','foreign'))
        for tag in (('own','foreign','small') if domain == 'fiqa' else ('own','foreign')):
            info = ctrl['runs'][tag]
            key = 'ridge/' + info['adapter'] + '.npz'
            if expected['ridge_'+domain]['sha256'][key] != info['adapter_sha256']:
                raise ValueError('wrong control ' + key)
            cohort.add(tag, {0:post / f'{stem}.{tag}.jsonl'}, index, {0:info['ranks_sha256']})
            tests['ridge_'+tag] = (tag,'bge')
        if digest(post / f'{stem}.return.jsonl') != digest(post / f'{stem}.own.jsonl'):
            raise ValueError('did not recover search after the switch')
        for name, pair in tests.items():
            cohort.diff(*pair)
            scores = cohort.cache[' vs '.join(pair)]['scores']
            for lang, values in scores.items():
                for metric in ('ndcg10','recall50'):
                    for field in ('delta','candidate','ci95'):
                        reported = summary[domain]['comparisons'][name][lang][metric]
                        np.testing.assert_allclose(values[metric][field],reported[field],atol=1e-9,rtol=0)
        for candidate in ('own','rrf_maps'):
            cohort.diff(candidate,'maps' if candidate=='own' else 'bge')
        result[domain] = cohort.export()
    return result

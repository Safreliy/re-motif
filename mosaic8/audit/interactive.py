"""Validate fresh corpus encodings and warm timings of the shipped search CLI."""
from math import ceil

from .bank import read
from .domains import check
from .paired import digest, rows, unique


def verify_indexes(folder, data, lock):
    evidence = read(folder / 'checks.json')
    output = {}
    for domain in ('pg','fiqa'):
        path = folder / domain
        ref = evidence[domain]
        result = {}
        for name, limit in (('dev',96), ('docs',256)):
            m = read(path / f'{name}.json')
            info = ref[name]
            if (info['max_abs'] or m['resumed'] or m['config']['limit'] != limit
                    or m['config']['count'] != sum(1 for _ in rows(data/domain/f'{name}.jsonl'))
                    or not (info['original']==info['fresh']==lock['files'][f'cache/{domain}/{name}.npy']==m['sha256'])):
                raise ValueError('index reconstruction changed ' + name)
            result[name] = m
        for k in ('original','fresh'):
            f = path / (k+'.jsonl')
            if digest(f)!=ref[k]['ranks_sha256'] or ref[k]!=ref['original']:
                raise ValueError('rank mismatch')
            check(unique(rows(data/domain/'dev.jsonl')), f, ref[k]['metrics'])
        output[domain] = result
    return output


def verify_query(folder, data, lock):
    info = read(folder / 'timings.json')
    if (info['selection_sha256'] != lock['files']['mosaic8/train/plans/ce_selection.json']
            or info['seed'] != 81 or info['warmup'] != 12 or info['top'] != 3):
        raise ValueError('unexpected CLI plan')
    roles = ['base','primary','matched_control','lora_control']
    result = {k:v for k,v in info.items() if k!='runs'}
    for domain in ('pg','fiqa'):
        questions = unique(rows(data / domain / 'dev.jsonl'))
        docs = {doc['id'] for doc in rows(data / domain / 'docs.jsonl')}
        runs = [r for r in info['runs'] if r['domain']==domain]
        block = result[domain] = {}
        for step, (role, run) in enumerate(zip(roles+roles[::-1],runs,strict=True)):
            sha = None
            if role!='base':
                pick, = [v for v in lock['variants'] if v['role']==role and v.get('map_domain')==domain]
                file, = [p for p in pick['inputs'] if p.endswith('.81.pt')]
                sha = lock['files'][file]
            ranks = folder / run['rankings']
            if (run['role']!=role or run['step']!=step or sha!=run['map_sha256']
                    or lock['files'][f'cache/{domain}/docs.npy']!=run['index_sha256']
                    or digest(ranks)!=run['sha256']):
                raise ValueError('inconsistent profile')
            values = unique(rows(ranks))
            elapsed = sorted(run['query_ms'])
            if (list(values)!=list(questions) or len(elapsed)!=len(questions) or elapsed[0]<=0):
                raise ValueError('questions and measurements do not align')
            for row in values.values():
                hits = row['hits']
                if len(hits)!=3 or any(page not in docs for page,_ in hits):
                    raise ValueError('invalid search result')
                if sorted(hits,key=lambda x:-x[1])!=hits:
                    raise ValueError('unsorted search result')
            target = block.setdefault(role,dict(sha256=run['sha256'],p50=[],p95=[],select=[]))
            if target['sha256']!=run['sha256']:
                raise ValueError('different hits on second pass')
            target['select'].append(run['select_ms'])
            for p in (50,95):
                value = elapsed[ceil(len(elapsed)*p/100)-1]
                if value!=run[f'p{p}_ms']:
                    raise ValueError('wrong latency percentile')
                target[f'p{p}'].append(value)
    return result

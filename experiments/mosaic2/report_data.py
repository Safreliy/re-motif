"""Recompute report cells from the operator's raw logs, cross-check the audit."""
import json
import math
from collections import defaultdict
from functools import lru_cache
from statistics import fmean

from .export import unpack, web_model
from .verify_models import MODELS, require, verify

D = MODELS.parent
KEY = ('phase','geometry','address','k','W','L','method','scale','family')
FAMILIES = ('local','remote')


def grouped(root=D):
    buckets = defaultdict(list)
    for file in sorted((root/'raw').glob('*/metrics.jsonl')):
        for r in map(json.loads, file.read_text().splitlines()):
            buckets[tuple(r[k] for k in KEY)].append(r)
    result = {}
    for key, rows in sorted(buckets.items()):
        g = dict(zip(KEY,key))
        test = g['phase']=='test'
        banks = range(10,15) if test else range(2)
        names = [f"{g['family']}-{g['phase']}-{i:02}" for i in range(16 if test else 8)]
        lookup = {(r['bank_seed'],r['program_id']):r for r in rows}
        grid = [[lookup[b,p] for p in names] for b in banks]
        require(len(lookup)==len(rows)==len(names)*len(banks),f'Unexpected group {key}')
        g['rows'] = rows
        g['grid'] = grid
        g['values'] = [[r['nmse'] for r in row] for row in grid]
        g['programs'] = dict(zip(names,map(fmean,zip(*g['values']))))
        g['mean'] = fmean(g['programs'].values())
        g['soft_mean'] = fmean(r['soft_nmse'] for r in rows)
        for field in ('bank_bits','map_bits','mac','params','shots','queries','updates'):
            g[field], = {r[field] for r in rows}
        result[key] = g
    return result


def crosscheck(groups, audit):
    require(len(groups)==len(audit['groups']),'Audit group count')
    for cell in audit['groups']:
        key = tuple(cell[k] for k in KEY)
        g = groups[key]
        for k in ('mean','soft_mean','map_bits','bank_bits','params','mac'):
            require(math.isclose(g[k],cell[k],abs_tol=1e-12), f'Audit mismatch {key} {k}')
        for p,v in g['programs'].items():
            require(math.isclose(cell['by_program'][p],v,abs_tol=1e-12), f'{key} {p}')
        if 'vs_random' in cell:
            pair = comparison(find(groups,g,method='random'),g)
            for k in ('control','transfer','relative','delta','passes'):
                require(math.isclose(pair[k],cell['vs_random'][k],abs_tol=1e-12),f'{key} {k}')
            for k in ('ci_delta','ci_relative'):
                for a,b in zip(pair[k],cell['vs_random'][k],strict=True):
                    require(math.isclose(a,b,abs_tol=1e-12),f'{key} {k}')


def find(groups, base=None, **changes):
    filters = {k:base[k] for k in KEY if k!='scale'} if base else {}
    filters.update(changes)
    hits = [g for g in groups.values() if all(g[k]==v for k,v in filters.items())]
    require(len(hits)==1,f'Expected one match for {filters}, got {len(hits)}')
    return hits[0]


def comparison(control, learned):
    from .stats import paired
    for a,b in zip(control['grid'],learned['grid'],strict=True):
        for x,y in zip(a,b,strict=True):
            for k in ('split_hash','program_id','map_seed','bank_seed','updates','shots','queries'):
                require(x[k]==y[k],f'Pair mismatch {k}')
    return paired(control['values'],learned['values'])


@lru_cache(maxsize=8)
def checkpoint(path):
    return json.loads((D/path).read_text())


def diagnostics(g):
    def avg(field,level):
        return fmean(checkpoint(r['diagnostic'])['layers'][level][field][r['task']]
                     for r in g['rows'])
    return [[avg(field,l) for field in ('variance','saturated','grad_variance')]
            for l in range(g['L'])]


def reach(m):
    w = len(m['x'][0])
    states = [[{i} for i in range(w)]]
    for layer in m['layers']:
        row = [set() for _ in layer['scale']]
        for src,dst,_,_,_,lag in layer['edges']:
            row[dst].update(states[-lag][src])
        states.append(row)
    return sum(map(len,states[-1]))/w**2


def models():
    result = {}
    for p in sorted(MODELS.glob('*.nm2')):
        m = unpack(p.read_bytes())
        verify(m)
        r = m['meta']
        key = tuple(r[k] for k in ('geometry','address','k','W','L','family'))
        result[key] = web_model(m)
    return result

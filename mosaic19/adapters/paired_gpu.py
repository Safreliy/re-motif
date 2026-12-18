"""Verify completed GPU logs against common dev tasks and compare runs."""
import json
from itertools import combinations
import math
from pathlib import Path
import sys

from mosaic19.protocol.bootstrap import paired
from .sql_compare import compare
from .sql_exact import interval


def load(path,ref):
    records = list(map(json.loads,path.read_bytes().splitlines()))
    def rows(name):
        return [r for r in records if r['event']==name]
    start, = rows('start')
    sql, = rows('sql')
    assert start['args']['depth']==40 and all(r['pid']==start['pid'] for r in records)
    assert [r['layer'] for r in rows('layer')]==list(range(40))
    dev = {r['id']:r for r in rows('dev')}
    assert len(dev)==len(rows('dev'))==len(ref)==21
    for i,r in dev.items():
        assert r['token_sha256']==ref[i]['token_sha256']
        assert r['targets']==ref[i]['metrics']['teacher']['targets']
    assert len(rows('total'))==2
    for t in rows('total'):
        group = [r for r in dev.values() if r['corpus']==t['corpus']]
        n = sum(r['targets'] for r in group)
        assert n==t['targets']
        assert math.isclose(math.exp(math.fsum(r['nll'] for r in group)/n),t['ppl'])
        assert math.isclose(sum(r['correct'] for r in group)/n,t['accuracy'])
    return dev,sql


def main(paths):
    old,new = paths
    def read(name):
        return json.loads(((new/name) if (new/name).exists() else old/name).read_bytes())
    manifest = read('sql_dev.json')
    network = read('network_full176.json')
    ref = {r['id']:r for r in network['rows']+network['prose']['rows']}
    runs = {'teacher':({i:r['metrics']['teacher'] for i,r in ref.items()},network['sql']['teacher'])}
    for name in ('q214','chosenple1','dp6ple1','b7ple1'):
        runs[name] = load(new/f'infer_{name}.jsonl',ref)
    results = {}
    for a,b in combinations(runs,2):
        x,s = runs[a]
        y,t = runs[b]
        res = dict(sql=compare(manifest,s,t),exact_pp_ci=interval(manifest,s,t),
                   pid=t['pid'],nll=t['nll'])
        for prose in (False,True):
            pairs = [dict(id=i,domain=r['domain'],targets=x[i]['targets'],
                          nll_t=x[i]['nll'],nll_s=y[i]['nll'],correct_t=x[i]['correct'],
                          correct_s=y[i]['correct']) for i,r in ref.items() if (r['domain']=='prose')==prose]
            res['prose' if prose else 'technical'] = paired(pairs)
        results[b+'-vs-'+a] = res
    print(json.dumps(results,indent=2))


if __name__=='__main__':
    main(list(map(Path,sys.argv[1:])))

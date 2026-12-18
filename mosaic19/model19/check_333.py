"""Audit published job 333 metrics only, using the approved comparison directions."""
import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path
from .frozen import sha
from .check_frozen_dev import check, KEY
from .paired_network import paired


def audit(manifest, roots):
    from mosaic19.protocol import bootstrap
    assert sha(manifest) == 'f831023571d96128bad2413b4a3dbde37f777858ca4a48588755a0a22bd05646'
    spec = json.loads(manifest.read_bytes())
    assert sha(Path(bootstrap.__file__)) == spec['language']['bootstrap_sha256']
    path = roots[0]/'network_frozen_test.json'
    assert sha(path) == '22292c6b26613f7adeedb7170759c6b1aa36294da071f87e6c7139832c0a6d7c'
    d = json.loads(path.read_bytes())
    dev = json.loads((roots[0]/'network_frozen_dev.json').read_bytes())
    check(roots, dev)
    assert d['split'] == 'test' and d['frozen_sha256'] == KEY == spec['routed']['command'].split()[-1]
    assert d['manifest'] == dev['manifest'] and d['tokenizer'] == dev['tokenizer']
    names = spec['routed']['variants']
    assert set(d['sql']) == set(names)
    tasks = d['sql']['teacher']['rows']
    assert len(tasks) == len({r['id'] for r in tasks}) == 24
    assert Counter(r['gold'] for r in tasks) == {k:6 for k in range(4)}
    for key in ('db_sha256','token_sha256','prompt_sha256'):
        assert not {r[key] for r in tasks}.intersection(r[key] for r in dev['sql']['teacher']['rows'])
    for s in d['sql'].values():
        for row, task in zip(s['rows'],tasks,strict=True):
            assert all(row[k]==task[k] for k in ('id','gold','db_sha256','prompt_sha256','token_sha256'))
            assert row['correct']==int(row['pred']==task['gold'])
        assert s['n']==len(tasks) and s['correct']==sum(r['correct'] for r in s['rows'])
        assert s['accuracy']==s['correct']/s['n']
        assert math.isclose(s['nll'],math.fsum(r['nll'] for r in s['rows'])/s['n'])
    seen = {r['token_sha256'] for g in (dev,dev['prose']) for r in g['rows']}
    for domain,g in [('tech',d),('prose',d['prose'])]:
        expected = spec['language'][domain]
        rows = g['rows']
        start,end = expected['ids_inclusive']
        assert [r['id'] for r in rows]==list(range(start,end+1))
        assert Counter(r['domain'] for r in rows)==({'docs':5,'python':11} if domain=='tech' else {'prose':4})
        assert g['data']==expected['sha256'] and set(g['summary'])==set(names)
        for r in rows:
            h = r['token_sha256']
            assert h not in seen and len(bytes.fromhex(h))==32
            seen.add(h)
            assert set(r['metrics'])==set(names) and all(v['targets']==255 for v in r['metrics'].values())
        for name,s in g['summary'].items():
            assert s['targets']==expected['max_targets']==255*len(rows)
            assert s['accuracy']==sum(r['metrics'][name]['correct'] for r in rows)/s['targets']
        for b,a in spec['routed']['pairs_candidate_reference']:
            pair = next(paired(dict(rows=rows,summary={a:g['summary'][a],b:g['summary'][b]})))
            out = dict(domain=domain,reference=a,candidate=b,ppl=g['summary'][b]['ppl'],kl=g['summary'][b]['kl'])
            data = [dict(id=r['id'],domain=r['domain'],targets=255,
                         nll_t=r['metrics'][a]['nll'],nll_s=r['metrics'][b]['nll'],
                         kl_sum_t=r['metrics'][a]['kl_sum'],kl_sum_s=r['metrics'][b]['kl_sum']) for r in rows]
            intervals = bootstrap.paired(data)['ci95']
            for key,stat in [('nll','growth_pct'),('kl_sum','delta_kl')]:
                ci = intervals['growth_pct' if key=='nll' else 'delta_kl_vs_teacher']
                out[stat] = pair[stat]
                out[stat+'_wins'] = pair[stat+'_wins_B']
                for j,side in enumerate(('lo','hi')):
                    out[stat+'_'+side] = ci[j]
                    out[stat+'_exact4_'+side] = pair[stat+'_'+side] if domain=='prose' else ''
                loo = [math.fsum(t[key+'_s']-t[key+'_t'] for t in data if t!=skip)/(255*(len(rows)-1)) for skip in data]
                if key=='nll':
                    loo = [100*math.expm1(x) for x in loo]
                out[stat+'_loo_min'],out[stat+'_loo_max'] = min(loo),max(loo)
            yield out


if __name__=='__main__':
    results = list(audit(Path(sys.argv[1]),list(map(Path,sys.argv[2:]))))
    writer = csv.DictWriter(sys.stdout,fieldnames=list(results[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(results)

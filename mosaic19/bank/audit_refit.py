"""Audit L20 paired continuations. Run with merged summaries directory."""
from itertools import product
import json
import math
from pathlib import Path
import sys

from mosaic19.protocol.bootstrap import paired


def audit(root):
    def read(name):
        return json.loads((root / (name + '.json')).read_bytes())

    n = read('network_prefix176')
    local = read('refit_176')
    banks = read('banks_all_K176_q4x131_0_40')
    logs = {k: read(f'bank_L20_K176_S2_R0_{tag}_q4x131')
            for k, tag in [('initial','all'), ('refit','refit'), ('extra','extra')]}
    prefix = {k: banks[k]['path'] for k in ['0','3']}
    assert n['configs']['first_two'] == prefix
    assert all(n['sha256'][v] == banks[k]['sha256'] for k,v in prefix.items())
    assert banks['20']['sha256'] == logs['initial']['sha256']
    assert local['dev'] == logs['refit']['inputs']['dev']['sha256']
    assert local['docs'] == [str(r['id']) for r in n['rows']]
    for k, log in logs.items():
        name = 'first_three' if k == 'initial' else k
        assert n['configs'][name] == {**prefix, '20':log['path']}
        assert log['sha256'] == n['sha256'][log['path']] == local['sha'][k]
        if k == 'initial':
            continue
        assert log['prior_sha256'] == local['sha']['initial']
        assert all(log[p] == logs['initial'][p] for p in ('ids','centers','trainable'))
        assert [log['args'][p] for p in ('steps','seed','batch','lr')] == [64,1902,128,.001]
        source = read('teacher_all' if k == 'extra' else 'teacher_changed176')
        captures = {c['split']:c for c in source if c['layer']==20}
        for split in ('train','calibration','dev'):
            x = log['inputs'][split]
            assert x['docs'] == logs['initial']['inputs'][split]['docs']
            assert x['sha256'] == captures[split]['sha256']
            assert captures[split]['identity_max_abs'] == 0

    def nmse(k, sample):
        docs = local[k]['docs']
        return sum(docs[i][2] for i in sample)/sum(docs[i][3] for i in sample)

    ids = '0123'
    report = dict(sha=local['sha'], nmse={k:nmse(k,ids) for k in logs})
    for k in ('initial','extra'):
        deltas = sorted(nmse('refit',s)-nmse(k,s) for s in product(ids,repeat=4))
        report['refit_minus_'+k] = [nmse('refit',ids)-nmse(k,ids),deltas[6],deltas[249]]
    full = read('network_full176')
    for split,run,reference in [('technical',n,full),('prose',n['prose'],full['prose'])]:
        docs = {r['id']:r for r in reference['rows']}
        assert len(run['rows']) == 4
        report[split] = {}
        for base in ('first_three','extra'):
            rows = []
            for r in run['rows']:
                assert docs[r['id']]['token_sha256'] == r['token_sha256']
                a,b = (r['metrics'][k] for k in (base,'refit'))
                assert a['targets'] == b['targets'] == 255
                rows.append(dict(id=r['id'],domain=r['domain'],targets=255,nll_t=a['nll'],nll_s=b['nll']))
            result = paired(rows)
            change = result['point']['growth_pct']
            report[split][base] = dict(ppl=[result['point'][x] for x in ('ppl_t','ppl_s')],
                growth_pct=[change,*result['ci95']['growth_pct']],
                delta_teacher_kl=run['summary']['refit']['kl']-run['summary'][base]['kl'],
                wins=sum(r['nll_s'] < r['nll_t'] for r in rows))
            assert math.isclose(change,100*(run['summary']['refit']['ppl']/run['summary'][base]['ppl']-1))
    return report


if __name__ == '__main__':
    print(json.dumps(audit(Path(sys.argv[1])),indent=2))

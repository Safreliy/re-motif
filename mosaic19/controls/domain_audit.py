"""Audit the m8/t8 calibration provenance, budgets and omitted energy by corpus."""
from pathlib import Path
import json
import sys
import statistics
import hashlib
from collections import Counter


def audit(root,include_floor=False,include_m12=False):
    def read(filename):
        return json.loads((root/f'{filename}.json').read_bytes())
    source = read('pilot')['docs']+read('prose')['docs']
    docs = {r['id']:r for r in source}
    token = {r['id']:r for r in read('energy')['docs']}
    blocks = read('energy_domain')
    initial = {r['layer']:r for r in read('teacher_all') if r['split']=='calibration'}
    extended = {r['layer']:r for r in read('teacher_domain')}
    sets = {'t4':list(range(200000,200004)), 't4extra':list(range(200004,200008)),
            'prose':list(range(250000,250004))}
    for name,ids in sets.items():
        block = blocks[name]
        assert block['docs']==ids and len(block['token_sha256'])==4
        for doc,sha in zip(ids,block['token_sha256']):
            assert docs[doc]['split']=='calibration'
            assert token[doc]['token_sha256']==sha and token[doc]['tokens']==256
            assert all(r['sha256']!=docs[doc]['sha256'] for r in source if r['split']!='calibration')
        assert len(block['energy'])==len(block['counts'])==40
        for w,n in zip(block['energy'],block['counts']):
            assert len(w)==len(n)==256 and sum(n)==8192 and min(w)>=0 and sum(w)>0
    for i in range(40):
        assert extended[i]['split']=='calibration' and extended[i]['tokens']==3072
        assert initial[i]['counts']==blocks['t4']['counts'][i]
        assert extended[i]['counts']==list(map(sum,zip(*(b['counts'][i] for b in blocks.values()))))
    result = {}
    trials = {'t4':['t4'],'t8':['t4','t4extra'],'m8':['t4','prose']}
    if include_floor:
        trials['m8q2'] = trials['m8']
    if include_m12:
        trials['m12'] = ['t4','t4extra','prose']
    for name,used in trials.items():
        suffix = '' if name=='t4' else '_'+name
        plan = read('dp_plan'+suffix)
        cal = read('dp_calibration'+suffix)
        assert set(plan)==set(cal)==set(map(str,range(40)))
        ids = [str(d) for key in used for d in sets[key]]
        total = 0
        for k,bits in plan.items():
            i = int(k)
            row = cal[k]
            assert len(bits)==256 and set(bits)<={0,2,3,4,5,6}
            assert bits==row['bits'] and Counter(map(str,bits))==row['counts']
            assert row['docs']==ids and row['n']==len(ids)*256
            if name=='t4':
                assert row['calibration_sha256']==initial[i]['sha256']
            else:
                assert row['original_sha256']==initial[i]['sha256']
                assert row['calibration_sha256']==extended[i]['sha256']
                assert len(row['subset_sha256'])==64
                if name=='m8q2':
                    assert 0 not in bits and row['subset_sha256']==read('dp_calibration_m8')[k]['subset_sha256']
            payload = 393216*sum(bits)+49153*(256-bits.count(0))
            assert payload==row['payload'] and payload<=267387136
            total += payload
            assert row['dropped']==sum(blocks[t]['counts'][i][j] for t in used for j,q in enumerate(bits) if q==0)
        coverage = {}
        for label,groups in [('technical8',['t4','t4extra']),('technical_first4',['t4']),
                             ('technical_extra4',['t4extra']),('books4',['prose'])]:
            def energy(i):
                w = list(map(sum,zip(*(blocks[t]['energy'][i] for t in groups))))
                return sum(y for y,q in zip(w,plan[str(i)]) if q==0),sum(w)
            pairs = [energy(i) for i in range(40)]
            missed,all_energy = map(sum,zip(*pairs))
            coverage[label] = dict(mean_layer_share=statistics.mean(x/y for x,y in pairs),
                                   pooled_share=missed/all_energy,fit_blocks=sorted(set(used)&set(groups)))
        result[name] = dict(docs=ids,bytes=total,ratio=40*805502976/total,
                            sha256=hashlib.sha256((root/f'dp_plan{suffix}.json').read_bytes()).hexdigest(),
                            dropped_energy=coverage)
    return result


if __name__=='__main__':
    print(json.dumps(audit(Path(sys.argv[1]),'--floor' in sys.argv,'--m12' in sys.argv),indent=2,allow_nan=False))

"""Verify supplemental series without depending on live PT storage outside the repo."""
from itertools import product
import json
import sys
from gpu_audit import sha
from gpu_confirm import PAIRS,TASKS
from gpu_ledger import ROOT,records


def group(root,series,methods,seeds,budgets):
    expected=set(product(methods,TASKS,seeds,range(3),budgets))
    count=predictions=0
    for name in series:
        plan=root/(name+'.plan')
        window=json.loads((root/(name+'.done')).read_bytes())
        assert sha(plan)==window['sha256'] and window['code']==0
        meta=json.loads(plan.read_bytes())
        assert meta['freeze_commit']=='805de88'
        assert meta['test_sha256']=='20346045392ef322f8596d20171270aa29cdd4dee1f817f7f8646c3d87bdb086'
        assert meta['extension']==dict(v='7fd09ad',w='f653a2c',x='9b13fe6')[name[0]]
        for i,r in enumerate(records(root/name)):
            m,t,s,u,k=[r[key] for key in ('method','task','seed','support','k')]
            expected.remove((m,t,s,u,k))
            assert r['split']=='test' and r['checkpoint']==f'{name}/{i:05}.pt'
            assert r['n']==len(r['pred'])==(10000 if t=='c10all' else 500)
            assert r['correct']==sum(y==j//(1000 if t=='c10all' else 100) for j,y in enumerate(r['pred']))
            lib=root/r['source']
            assert sha(lib)==json.loads(lib.with_suffix('.json').read_bytes())['sha256']
            if name.startswith('x'):
                assert sha(lib)==r['source_sha'] and r['steps']==200 and r['batch']==128
            else:
                plan_job=meta['jobs'][i]
                assert all(r[key]==v for key,v in plan_job.items() if key!='mac')
                assert r['adapt']['pack']==8 and r['adapt']['batch']==256
                assert r['adapt']['reg']==.1
                assert r['mode']==('dag' if m.startswith('dag') else 'spatial')
                assert r['log']['winner']==r['log']['correct'].index(max(r['log']['correct']))
                idx=2*(s-(5 if name.startswith('v') else 0))+int(m.endswith('_grow'))
                assert lib.stem==f'{idx:05}'
                if name.startswith('w'):
                    assert all(r['mac'][key]==v for key,v in plan_job['mac'].items())
                    mac=r['mac']
                    assert mac['used_refit']==mac['Q'][r['log']['winner']]
                    assert mac['used_refit']+mac['left_refit']==mac['H']
                    assert mac['used_search']+mac['left_search']==mac['L']
                    assert min(mac['left_refit'],mac['left_search'])>=0
                    assert mac['count']==len(r['log']['correct'])
                else:
                    assert len(r['log']['correct'])==32
            predictions+=r['n']
            count+=1
    assert not expected
    return dict(queues=series,jobs=count,predictions=predictions)


def audit(root=ROOT):
    return dict(
        sensitivity=group(root,[f'v{j}0{i}' for j in [1,2] for i in range(3)],PAIRS,range(5,20),[100,20]),
        mac=group(root,['w100','w200'],PAIRS,range(5),[100,20]),
        historical=group(root,['x02','x03'],['iii_exact'],range(5),[100,20]))


if __name__=='__main__':
    print(json.dumps(audit(),indent=2))

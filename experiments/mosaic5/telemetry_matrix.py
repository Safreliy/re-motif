"""Compare a14 against the a15 reference by predeclared bank groups."""
from pathlib import Path
import statistics,json,sys
import numpy as np

def summary(root):
    rows=[]
    for plan in ['a14','a15']:
        for f in (root/plan).glob('*.json'):
            r=json.loads(f.read_bytes())
            if r['method']=='source' or r['method']=='trunk': continue
            name='short_'+r['method']+'_st80' if plan=='a15' else r['method']
            sched,method,variant=name.split('_',2)
            rows.append(dict(r,sched=sched,arm=method,variant=variant))
    assert len(rows)==540
    checks=[]
    out={}
    for bank in range(3):
        early,late,eg,lg=[json.loads((root/f'a14/s_{s}{bank}.json').read_bytes())
                         for s in ['early_static','late_static','early_frequency','late_frequency']]
        assert all(len({r[k] for r in [early,late,eg,lg]})==1 for k in ['sampled_sha','aug_sha','head_sha'])
        assert early['final_sha']==late['final_sha']
        for task in ['c10','c11']:
            for support in range(3):
                sel=[r for r in rows if r['bank']==bank and r['task']==task and r['support']==support]
                assert len(sel)==30 and len({r['head_sha'] for r in sel})==1
                for v in set(r['variant'] for r in sel):
                    group=[r for r in sel if r['variant']==v]
                    assert len({(r['sampled_sha'],r['aug_sha']) for r in group})==1
                    a,b=[r for r in group if r['arm']=='static' and r['sched']!='short']
                    assert a['map_sha']==b['map_sha'] and a['logits_sha']==b['logits_sha']
        checks.append(dict(bank=bank,shared_static=early['final_sha'],sampled_sha=early['sampled_sha'],aug_sha=early['aug_sha']))
    for label,banks in [('paired',[0,1]),('additional',[2]),('all',[0,1,2])]:
        result={}
        for sched in ['short','early','late']:
            for variant in ['st80','st','st_aug','fixed','fixed_aug']:
                cells=[r for r in rows if r['bank'] in banks and r['sched']==sched and r['variant']==variant]
                result[sched+'_'+variant]={a:statistics.mean(r['acc'] for r in cells if r['arm']==a) for a in ['static','frequency']}
                result[sched+'_'+variant].update(both=statistics.mean(r['acc'] for r in cells),
                                                 fit_s=statistics.median(r['fit_s'] for r in cells))
        out[label]=result
    return dict(checks=checks,groups=out)

if __name__=='__main__':
    print(json.dumps(summary(Path(sys.argv[1])),allow_nan=False))

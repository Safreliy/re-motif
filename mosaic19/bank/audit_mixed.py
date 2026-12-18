"""Offline audit of calibration pilot #5269."""
import csv
import json
import math
import sys
from pathlib import Path
from .mixed_pilot import PLAN, LAYERS, ARGS, decision, digest, dp, FP8


def audit(root):
    def read(name):
        return json.loads((root/(name+'.json')).read_bytes())

    run = read('b7m8_pilot')
    assert run['plan']==digest(root/'dp_plan_m8.json')==PLAN
    assert run['args']==ARGS
    plan, refs = read('dp_plan_m8'), read('dp_calibration_m8')
    assert [r['layer'] for r in run['rows']]==list(LAYERS)
    for r in run['rows']:
        i = r['layer']
        ref = refs[str(i)]
        data = r['inputs']
        assert data['train']==[str(j+k) for j in (100000,150000) for k in range(4)]
        assert data['calibration']==ref['docs']==[str(j+k) for j in (200000,250000) for k in range(4)]
        for key,src,split in [('tech','teacher_all','train'),('prose','teacher_prose_train','train'),
                              ('technical','teacher_domain','calibration')]:
            rec, = [x for x in read(src) if x['layer']==i and x['split']==split]
            assert rec['sha256']==data['sha'][key] and rec['identity_max_abs']==0
        assert data['sha']['technical']==data['sha']['books']==ref['calibration_sha256']
        layout=r['layout']
        assert plan[str(i)]==ref['bits']
        assert layout==json.loads(json.dumps(dp.plan(ref['bits'])))
        k=len(layout['centers'])
        assert layout['weight_bytes']==ref['payload']-k
        assert sum(r['payload'].values())==layout['weight_bytes']+2048*k+6144
        assert sum(r['payload'].values())<=r['bytes']<=FP8//3
        for domain in ('technical','books'):
            row=dict(layer=i,domain=domain,serialized=r['bytes'],ratio=FP8/r['bytes'],sha256=r['sha256'])
            for m in ('raw','diagonal','shared'):
                score=r['scores'][m][domain]
                sums=score['docs']
                assert set(sums)==set('0123')
                val=sum(x[2] for x in sums.values())/sum(x[3] for x in sums.values())
                assert math.isclose(val,score['moe_nmse'],rel_tol=2e-6)
                row[m]=score['moe_nmse']
            yield row
    for key,value in decision(run['rows']).items():
        assert run[key]==value
    for domain,values in run['geomean'].items():
        yield dict(layer='geomean',domain=domain,**values)


if __name__=='__main__':
    rows=list(audit(Path(sys.argv[1])))
    w=csv.DictWriter(sys.stdout,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)

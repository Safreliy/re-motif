"""Post-hoc integrity and paired checks for the final-layer SQL pilot."""
import json
import math
from pathlib import Path
import sys

from .sql_exact import interval
from .sql_compare import compare


def audit(r,manifest):
    assert r['splits']['dev']['tasks']==manifest['tasks']
    seen = set()
    for s in ['train','calibration','dev']:
        tasks = r['splits'][s]['tasks']
        keys = {q[k] for q in tasks for k in ['id','db_sha256','prompt_sha256','token_sha256']}
        assert not seen.intersection(keys)
        seen.update(keys)
        print(s,len(tasks),len(set(q['db_sha256'] for q in tasks)))
        for method,score in r['outputs'][s]['scores'].items():
            assert len(score['rows'])==score['n']==len(tasks)
            assert score['correct']==sum(x['correct'] for x in score['rows'])
            assert score['accuracy']==score['correct']/len(tasks)
            assert math.isclose(score['nll'],sum(x['nll'] for x in score['rows'])/len(tasks))
            assert all(row[k]==q[k] for row,q in zip(score['rows'],tasks,strict=True)
                       for k in ['id','token_sha256','db_sha256','gold','prompt_sha256'])
            print(method,score['correct'],round(score['nll'],6))
    fits = r['fits']
    assert min(fits,key=lambda k:fits[k]['selected_calibration'])==r['best']
    scores = r['outputs']['dev']['scores']
    for name,fit in fits.items():
        history = fit['history']
        assert [v['step'] for v in history]==[0,1,2,4,8,16]
        selected = min(history,key=lambda h:h['calibration'])
        assert selected['step']==fit['selected']
        assert selected['calibration']==fit['selected_calibration']
        assert abs(r['outputs']['calibration']['scores'][name]['nll']-selected['calibration'])<1e-4
        assert fit['trainable']==(512 if name=='static' else 26112)
        assert fit['extra_bytes']==4*fit['trainable']
        print(name,fit['selected'],fit['trainable'],r['bank_bytes']+fit['extra_bytes'],fit['fit_s'])
        print(compare(manifest,scores['fixed'],scores[name]),interval(manifest,scores['fixed'],scores[name]))


if __name__=='__main__':
    audit(*(json.loads(Path(p).read_bytes()) for p in sys.argv[1:]))

"""Compare the cal-only diagnostic with an untouched Spec run."""
import json
import random
from statistics import mean
from .ledger import sha
import sys
from pathlib import Path


def rows(path):
    h,*lines = map(json.loads,Path(path).read_text().splitlines())
    cal,edits = {},{}
    for v in lines:
        if 'restart' in v:
            cal = {k:r for k,r in cal.items() if k<=v['restart']}
            edits = {k:r for k,r in edits.items() if k[0]<=v['restart']}
        if 'step' in v:
            cal[v['step']] = v
        if 'edit' in v:
            r = v['edit']
            edits[r['step'],r['layer']] = r
    return h,cal,edits,lines


def compare(original,control):
    h,a,ea,raw = rows(original)
    g,b,eb,lines = rows(control)
    assert h['config']==g['config'] and h['params']==g['params']
    assert g['diagnostic']=='spec25_zero_delta_cal_only'
    assert g['initial_sha']==g['reference_initial_sha']
    assert lines[-1]['diagnostic_complete'] and lines[-1]['nonzero_deltas']==0
    assert lines[-1]['sha']==lines[-2]['sha256']
    for k in ('train_sha','cal_sha','torch_version'):
        assert g[k]==h[k]
    for k,v in h['code'].items():
        assert g['code'][k]==v
    for k,v in h['args'].items():
        if k not in ('out','root','cal','resume'):
            assert g['args'][k]==v
    first = int(h['args']['steps'])//6
    assert a.keys()==b.keys() and ea.keys()==eb.keys()
    assert min(ea)[0]==first and len(eb)==4*h['config']['layers']
    checks = {s:{k:a[s][k]==b[s][k] for k in ('train','docs','load','norm','cal','lr')}
              for s in a if s<=first}
    assert checks
    first_equal = [ea[k]==eb[k] for k in ea if k[0]==first]
    stages = {}
    for step in sorted(set(i for i,_ in ea)):
        keys = [k for k in ea if k[0]==step]
        diffs = [abs(v-w) for k in keys for v,w in zip(ea[k]['scores'],eb[k]['scores'],strict=True)]
        stages[step] = dict(score_count=len(diffs),changed=sum(v!=0 for v in diffs),
                            max_abs=max(diffs),same_order=sum(ea[k]['added']==eb[k]['added'] for k in keys),
                            active_overlap=sum(len(set(ea[k]['active'])&set(eb[k]['active'])) for k in keys))
    last = int(h['args']['steps'])
    assert last==max(a)
    assert lines[-1]['selected']==sum(len(eb[k]['active']) for k in eb if k[0]==max(stages))
    assert sha(Path(__file__).with_name('control.py'))==g['code']['mosaic26.a.control']
    for file,expected in ((original,raw[-1]['sha256']),(control,lines[-2]['sha256'])):
        file = Path(file)
        receipt = file.parent/'gpu.receipt.json'
        if receipt.exists():
            r = json.loads(receipt.read_text())
            assert r['status']=='passed' and r['returncode']==0
            assert r['outputs_sha256']['out/'+file.name]==sha(file)
            assert r['outputs_sha256']['out/'+file.with_suffix('.pt').name]==expected
    diff = [x-y for x,y in zip(a[last]['docs'],b[last]['docs'],strict=True)]
    assert len(diff)==int(h['args']['docs'])
    assert abs(mean(diff)-(a[last]['cal']-b[last]['cal']))<1e-10
    rng = random.Random(2601)
    samples = sorted(sum(rng.choices(diff,k=len(diff)))/len(diff) for _ in range(20000))
    return dict(spec_log=sha(Path(original)),control_log=sha(Path(control)),
                stages=stages,selected=lines[-1]['selected'],nonzero_deltas=lines[-1]['nonzero_deltas'],
                final_spec=a[last]['cal'],final_control=b[last]['cal'],final_diff=diff,
                improved_docs=sum(v<0 for v in diff),descriptive_ci95=[samples[499],samples[19499]],
                initial_sha=g['initial_sha'],early=checks,first_equal=sum(first_equal),
                first_count=len(first_equal),checkpoint=lines[-1]['sha'],control_code=g['code']['mosaic26.a.control'],
                cal_spec_minus_control={s:a[s]['cal']-b[s]['cal'] for s in a})


if __name__=='__main__':
    print(json.dumps(compare(*sys.argv[1:]),indent=2))

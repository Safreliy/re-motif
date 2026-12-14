"""Predict wall time by plan, without model scores. Run in runs/."""
import json
from pathlib import Path
from queue_stages import sequence
from telemetry_reserve import timings


def forecast(root):
    earlier=timings(root,'pyr64',True)
    p09={p.stem:json.loads(p.read_bytes()) for p in (root/'p09').glob('*.json')}
    assert len(p09)==16
    assert all(r['positions']==49999 for r in p09.values())
    assert len({r['order_sha'] for k,r in p09.items() if k.startswith(('pyr','local'))})==1
    profiles={k:r['total_s'] for k,r in p09.items()}
    baseline=earlier['seconds']
    def predict(j):
        m=j['method']
        full=j['task']=='c10all' and j['k']==0
        if m.startswith('local'):
            return profiles['local64_st'] if full else earlier['local_st_s']
        if m in ('static','frequency'):
            return profiles['pyr64_st'] if full else baseline['adapt']
        if full:
            return profiles.get(m,profiles.get('pyr64_'+m))
        if m.startswith('iv_') and (j['k']==500 or not j['k']):
            n=2500 if j['k']==0 else 5000
            return baseline[m]+profiles[m]*n/49999
        return baseline[m]
    estimates={}
    for name,jobs in sequence():
        estimates[name]=sum(map(predict,jobs))
    total=earlier['source_confirm_min']+sum(estimates.values())/60
    return dict(simulated_source_only=True,positions=49999,order_sha=p09['pyr64_st']['order_sha'],
                simulated_seconds=profiles,source_and_confirm_min=earlier['source_confirm_min'],
                test_seconds=estimates,raw_min=total,
                startup_allowance_s_per_test_plan=4.0,
                guarded_min=total*1.2+4*len(estimates)/60,
                replay_extra_min=4)


def remaining(root,estimates):
    nominal=actual=0.
    done=[]
    for name,duration in estimates['test_seconds'].items():
        file=root/(name+'.done')
        if file.exists():
            marker=json.loads(file.read_bytes())
            assert marker['code']==0
            actual+=marker['end']-marker['start']
            nominal+=duration+4
            done.append(name)
    pending={k:v+4 for k,v in estimates['test_seconds'].items() if k not in done}
    multiplier=max(1.2,actual/nominal) if done else 1.2
    return dict(plans_done=len(done),measured_test_min=actual/60,
                guard=multiplier,remaining_test_min=sum(pending.values())*multiplier/60)


if __name__=='__main__':
    root=Path('.')
    result=forecast(root)
    print(json.dumps(dict(result,progress=remaining(root,result)),indent=2))

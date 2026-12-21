"""Recompute one A short ABBA screen from a plan, case and optional terminal."""
from pathlib import Path
import json, math, sys, struct
import numpy as np
from check_s import require, sha


def token_sha(ids):
    return sha(struct.pack(f'<{len(ids)}I', *ids))


def check(plan, receipt, terminal=None):
    p, c = json.loads(plan), json.loads(receipt)
    require(p['stage']=='short' and p['phase_bind']=='batch_decode_v1' and
            p['require_match'] and sha(plan)==c['plan_sha256'], 'plan')
    a, b = 'sequential', 'batched'
    t, = p['tasks']
    r = c['row']
    names = [f['name'] for f in t['prefixes']]
    size, steps = len(names), t['steps']
    require(len(set(names))==size and size in (1,2,4,8) and not t['profile'], 'prefixes')
    require(r['input_sha256']==t['input_sha256'] and r['case_id']==t['case_id'], 'input')
    if r['stop']=='timeout':
        require(r['tokens']==0 and r['wall_s']>=p['timeout_s'], 'timeout accounting')
        if terminal:
            term = json.loads(terminal)
            require(term['plan_sha256']==sha(plan) and term['receipts']==[sha(receipt)],'terminal')
            require(term['status']=='stopped' and term['timeouts']==[t['case_id']], 'timeout terminal')
        return dict(case=r['case_id'],sha256=sha(receipt),timeout_s=r['wall_s'],token_match=None,
                    arms=None,ci95=None,scope='Timeout. No completed sample or performance estimate.')
    require(r['order']==t['order']==[a,b,b,a] and r['warmup_s']>0, 'order')
    require(steps==8 and r['tokens']==steps+1 and r['stop']=='pilot_cap', 'step count')
    ids = r['output_ids']
    for arm in (a,b):
        require(len(ids[arm])==size and all(len(seq)==steps+1 for seq in ids[arm]), 'id census')
    require(token_sha(sum(ids[b],[]))==r['output_token_sha256'],'output')
    drifts = []
    for family, ref, test in zip(names,ids[a],ids[b],strict=True):
        diff = [i for i in range(steps+1) if ref[i]!=test[i]]
        if diff:
            i = diff[0]
            drifts.append(dict(prefix=family,first_index=i,reference=ref[i],batch=test[i],different=len(diff)))
    require(r['token_match'] is (not drifts),'flag')
    if terminal:
        term = json.loads(terminal)
        require(term['plan_sha256']==sha(plan) and term['receipts']==[sha(receipt)],'terminal')
        require(not drifts or term['status']=='stopped','circuit breaker')
    metrics = iter(r['metrics'])
    result = {}
    for arm in (a,b):
        records = [m for m in r['metrics'] if m['arm']==arm]
        require(sum(m['batch'] for m in records)==2*size, 'workload')
        duration = sum(m['decode_s'] for m in records)
        energies = [m['gpu_sample'].get('energy_j') for m in records]
        repeats = np.array([m['decode_s'] for m in records]).reshape(2,-1).sum(axis=1)
        result[arm] = dict(pooled_tps=steps*size*2/duration,
            geometric_tps=steps*size/math.sqrt(repeats[0]*repeats[1]),
            device_step_ms_p50_p95=np.quantile([v for m in records for v in m['device_step_ms']],[.5,.95]).tolist(),
            ttft_s_p50_p95=np.quantile([m['ttft_s'] for m in records],[.5,.95]).tolist(),
            prefill_plus_decode_j=sum(energies) if all(v is not None for v in energies) else None)
    for arm in t['order']:
        for group in ([ids[b]] if arm==b else [[seq] for seq in ids[a]]):
            m = next(metrics)
            require(m['arm']==arm and m['batch']==len(group),'ABBA record')
            require(m['token_sha256']==[token_sha(seq) for seq in group], 'repeat parity')
            require(math.isclose(m['decode_s']*m['decode_tps'],steps*len(group)) and
                    len(m['device_step_ms'])==steps and not m['profile_instrumented'],'duration')
    require(next(metrics,None) is None,'excess records')
    return dict(case=r['case_id'],sha256=sha(receipt),arms=result,first_drifts=drifts,
                exact_sequences=size-len(drifts),token_match=not drifts,
                diagnostic_geometric_ratio=result[b]['geometric_tps']/result[a]['geometric_tps'],ci95=None,
                scope='One open batch. Repetitions are not independent. Mismatch blocks speed qualification.')


if __name__=='__main__':
    print(json.dumps(check(*(Path(p).read_bytes() for p in sys.argv[1:])),indent=2))

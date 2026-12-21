"""Supplement queue admission with the 85-second per-arm ceiling in e605a0f."""
import json,sys,math,struct
from pathlib import Path
from check_s import sha,require

def check(short,terminal,case):
    plan=json.loads(short)
    term=json.loads(terminal)
    receipt=json.loads(case)
    require(sha(short)==term['plan_sha256']==receipt['plan_sha256'],'plan')
    require(term['stage']==plan['stage']=='short' and term['status'] in {'complete','stopped'},'short status')
    require(term['receipts']==[sha(case)] and not term['missing'],'case')
    require(term['phase_bind']==plan['phase_bind']=='paired_decode_v1','phase')
    task,=plan['tasks']
    r=receipt['row']
    require(task['case_id']==r['case_id'] and task['input_sha256']==r['input_sha256'],'task')
    require(r['token_match'] is True and r['output_ids']==r['reference']['output_ids'],'parity')
    require(task['timeout_s']==85 and plan['timeout_s']==180 and plan['required_tokens']==129,'threshold')
    require(r['stop']=='pilot_cap' and r['reference']['stop']=='fixed','short stop')
    predicted=[]
    for arm in [r['reference'],r]:
        require(arm['decoded_tokens']==task['steps']==len(arm['output_ids'])-1==8,'step count')
        require(all(0<arm[k]<math.inf for k in ('ttft_s','decode_s')),'timing')
        predicted.append(arm['ttft_s']+128*arm['decode_s']/arm['decoded_tokens'])
    overhead=max(r['warmup_s'],max(r['wall_s'],r['elapsed_s'])-sum(a['ttft_s']+a['decode_s'] for a in [r,r['reference']]))
    total=sum(predicted)+overhead
    require(sha(struct.pack('<9I',*r['output_ids']))==r['output_token_sha256'],'output hash')
    require(sum(r['accepted_lengths'])==r['accepted'] and sum(r['proposal_lengths'])==r['proposed'],'counts')
    require(len(r['iterator_s'])+r['accepted']==8,'emission count')
    if max(predicted)>=85 or total>=180:
        require(term['status']=='stopped','dispatch failed to stop')
    ref=r['reference']
    base_tps=8/ref['decode_s']
    cost=r['decode_s']
    times={key:r[key] for key in ['verify_s','rollback_s','draft_s','fork_s']}
    require(0<=cost-sum(times.values())<.05,'timing consistency')
    return dict(case=r['case_id'],per_arm_s=predicted,projection_with_overhead_s=total,
                status=term['status'],token_match=True,accepted=r['accepted'],proposed=r['proposed'],
                reference_tps=base_tps,candidate_tps=8/cost,lift=ref['decode_s']/cost-1,
                measured_seconds=times,additional_peak_bytes=r['peak_allocated_bytes']-ref['peak_allocated_bytes'],
                break_even_s=ref['decode_s'],target_10pct_budget_s=ref['decode_s']/1.1,
                hypothetical_no_rollback_s=cost-r['rollback_s'],
                comment='Removing rollback alone with the same iteration count is a cost illustration, not a feasible verifier.',
                time_feasible=max(predicted)<85 and total<180,
                scope='Timing screen only. Require matching profile, code, prior hash and queue admission separately.')

if __name__=='__main__':
    report=check(*(Path(p).read_bytes() for p in sys.argv[1:]))
    print(json.dumps(report,indent=2))
    sys.exit(0 if report['time_feasible'] and report['status']=='complete' else 1)

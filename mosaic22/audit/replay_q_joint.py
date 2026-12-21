"""Reconcile both M-Q budgets and fixed NLL targets on the public pilot.

python -B mosaic22/audit/replay_q_joint.py mosaic22/results mosaic22/q_open
Optional final argument is the private operator NLL mirror containing six folders.
"""
import json
import math
import sys
from pathlib import Path
from statistics import mean
from datetime import datetime
from replay_q_plan import ORDER, recompute, load, HERE
from check_s import require


def reconcile(results, plans, mirror=None):
    timing=load(results/'Q-open-pilot/summary.json','a10345c1a37446f49ec05ba9888eb645fa313263e0dc8162a1aa81903de680f1')
    scores=load(HERE/'Q-open-scored.json','8c4b466b8ad7aa45bbb3e5445e33191fe1684bae7085718882c2b16b985a1173')
    generation=recompute(timing,scores,None,8400,0)
    joint=load(plans/'joint-sizing-open.json','39584cfa991fa28c0677cf8efe0b71048cfc8e6be9f22989f84384af269435a4')
    targets=load(HERE/'Q-open-NLL-binding.json','5c842f739b7d2c6e5bf4ca44d96c5e414c9800c3bfbf7863da7d3650ecb08a7a')
    numeric=load(plans/'nll-numeric-open.json',joint['open_nll_summary_sha256'])
    require(numeric['open_reference_tokens_sha256']==targets['open_reference_tokens_sha256'],'targets')
    operator=load(results/'Q-open-nll/summary.json',numeric['operator_summary_sha256'])
    require(operator['stage']=='nll' and not operator['short_counted_as_quality'],'stage')
    bindings=load(plans/'main-admission.json','3cd8bd9dc9fc0a35327fe46f9f013a1b5bd6ec97d465ac0eba92171b01101500')
    nll, costs = {}, {}
    for p in numeric['profiles']:
        name = p['arm']+'-'+p['domain']
        require(name in ORDER and name not in costs,'profile')
        obs=operator['arms'][name]
        require(obs['status']=='complete' and not obs['missing'] and not obs['timeouts'],'coverage')
        require(p['plan_sha256']==obs['plan_sha256'] and p['terminal_sha256']==obs['terminal_sha256'],'plan')
        require(0<1.25*p['startup_wall_s']<=p['startup_s']==120 and p['timeout_s']==180,'caps')
        if mirror:
            owner,worker,end = [load(mirror/name/(key+'.json'),p[key+'_sha256']) for key in ('owner','worker','terminal')]
            require(end['status']=='complete' and end['stage']=='bounded' and end['plan_sha256']==
                    owner['plan_sha256']==p['plan_sha256'] and end['receipts']==[r['case_sha256'] for r in p['scores']],'queue')
            elapsed = (datetime.fromisoformat(worker['utc'])-datetime.fromisoformat(owner['utc'])).total_seconds()
            require(abs(elapsed-worker['startup_wall_s'])<1 and worker['startup_wall_s']==p['startup_wall_s'],'startup')
        require(len(p['scores'])==3,'nll census')
        for i,(r,o) in enumerate(zip(p['scores'],obs['cases'],strict=True)):
            key=r['case_id']
            ref=targets['cases'][key]
            require(key==f"open-{p['domain']}-{i+1:02d}" and r['input_sha256']==bindings['open_prompt_token_sha256'][key],'prompt')
            require(all(r[k]==o[k] for k in ('case_id','tokens','input_sha256','nll_sum','wall_s','elapsed_s','case_sha256')),'summary')
            require(o['stop']=='fixed' and o['output_token_sha256']==r['target_token_sha256']==ref['target_sha256']
                    and r['tokens']==ref['target_tokens'] and r['prefill_tokens']==ref['prefill_tokens']
                    and r['combined_sha256']==ref['combined_sha256'],'answer')
            if mirror:
                item=load(mirror/name/f'case-{i:05d}.json',r['case_sha256'])
                row=item['row']
                require(item['plan_sha256']==p['plan_sha256'] and row['case_mode']=='nll' and row['input_token_match']
                        and row['measurement']=='fixed_reference_answer_nll' and row['model_arm']==p['arm']
                        and row['domain']==p['domain'] and all(row[k]==o[k] for k in ('case_id','tokens','input_sha256',
                        'output_token_sha256','nll_sum','elapsed_s','wall_s','stop')) and row['target_token_sha256']==ref['target_sha256'],'receipt')
            nll[p['arm'],key]=r['nll_sum']/r['tokens']
        costs[name]=1.25*max(max(r['wall_s'],r['elapsed_s']) for r in p['scores'])
        require(0<costs[name]<=180,'deadline')
    require(set(costs)==set(ORDER) and joint['profiles_in_order']==list(ORDER),'allocation')
    chosen=0
    for i,rec in enumerate(joint['candidates']):
        g=1920+i*sum(generation['guarded_s'].values())
        t=1920+i*sum(costs.values())
        fit=g<=8400 and t<=3600 and g+t<=min(12000,joint['available_s'])
        require(i+1==rec['families_per_domain'] and math.isclose(g,rec['generation_eta_s'])
                and math.isclose(t,rec['nll_eta_s']) and fit==rec['fits'],'joint budget')
        if fit:
            chosen=i+1
    require(chosen==joint['families_per_domain']==30,'planned count')
    effects={}
    for domain in ('sql','python','documents'):
        keys=[key for key in targets['cases'] if key.startswith('open-'+domain+'-')]
        effects[domain]=mean(nll['shared2001',key]-nll['dp6',key] for key in keys)
    return dict(raw_verified=bool(mirror),planned_n_per_domain=chosen,generation_s=g,nll_s=t,total_s=g+t,
                stress_generation_s=generation['full_cap_sensitivity_s'],open_family_mean_delta_nat_per_token=effects)


if __name__=='__main__':
    print(json.dumps(reconcile(*map(Path,sys.argv[1:])),indent=2))

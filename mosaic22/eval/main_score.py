"""Reconcile all six fixed main generation terminals before accessing references.

Usage: python -B main_score.py tokenizer.json private_dir audited_seals.json plans_dir queue_dir
audited_seals.json maps package IDs to SHA256 of the approved generation manifests.
"""
from pathlib import Path
import json
import sys
import numpy as np
from open_score import ARMS, CAPS, PROTOCOL, check, evaluate, references
from prefixes import digest, tokenizer, tokhash

LOCK='6802e39e7bea2c3bf9edb643cf572d64f3c620d85587f69309be47aca546d60a'
ORDER=[(a,d) for d in CAPS for a in (ARMS if d=='python' else ARMS[::-1])]
N=30
METRICS=('strict','extracted','format')


def names(domain):
    return [f'sealed-{domain}-{i:02d}' for i in range(1,N+1)]


def collect(plan_raw,folder,arm,domain,approved):
    """Check all public binding and completion evidence before joining labels."""
    key=f'Q-main-generation-{arm}-{domain}'
    plan_sha=digest(plan_raw)
    check(plan_sha==approved[key],'unapproved plan')
    plan=json.loads(plan_raw)
    terminal=(folder/'terminal.json').read_bytes()
    end=json.loads(terminal)
    check(plan_sha==end['plan_sha256'] and plan['stage']==end['stage']=='main' and
          plan['package_id']==end['package_id']==key and plan['q_phase']=='generation' and
          plan['q_domain']==domain and plan['q_model_arm']==arm and
          plan['protocol_sha256']==end['protocol_sha256']==PROTOCOL and
          plan['profile_sha256']==end['profile_sha256'] and
          plan['required_tokens']==CAPS[domain] and plan['series_s']==8400 and
          plan['timeout_s']==end['timeout_s']==180 and plan['startup_s']==120,'profile')
    tasks=plan['tasks']
    ordered=names(domain)
    check([t['case_id'] for t in tasks]==ordered and plan['planned_tasks']==N,'order')
    for task in tasks:
        check(task['model_arm']==arm and task['domain']==domain and task['cap']==CAPS[domain] and
              task['phase']=='generation' and task['mode']=='main' and task['open'] is False and
              tokhash(task['input_ids'])==task['input_sha256'] and
              set(task)=={'model_arm','domain','cap','phase','mode','open','input_ids','input_sha256',
                          'render_sha256','case_id'},'request schema')
    receipts=end['receipts']
    check(len(receipts)<=N and end['missing']==ordered[len(receipts):],'missing census')
    check(sorted(p.name for p in folder.glob('case-*.json'))==
          [f'case-{i:05d}.json' for i in range(len(receipts))],'orphan case')
    observed=[]
    timed=[]
    for i,sha in enumerate(receipts):
        data=(folder/f'case-{i:05d}.json').read_bytes()
        wrapper=json.loads(data)
        row=wrapper['row']
        task=tasks[i]
        check(digest(data)==sha and wrapper['plan_sha256']==plan_sha and
              row['case_id']==ordered[i] and row['input_sha256']==task['input_sha256'],'case seal')
        if row['stop']=='timeout':
            timed.append(ordered[i])
        else:
            check(row['case_mode']=='main' and row['model_arm']==arm and row['domain']==domain and
                  row['measurement']=='confirmed_quality_generation' and
                  row['output_token_sha256']==tokhash(row['output_ids']),'output binding')
        observed.append((row,sha))
    check(timed==end['timeouts'],'timeout census')
    status=end['status']
    check(status=='stopped' or (not end['missing'] and status==('incomplete' if timed else 'complete')),
          'terminal census')
    return dict(plan=plan_sha,terminal=digest(terminal),status=status), tasks, observed


def interval(groups):
    if min(map(len,groups))<3:
        return None
    rng=np.random.default_rng(220225)
    estimates=[]
    for group in groups:
        idx=rng.integers(len(group),size=(10000,len(group)))
        estimates.append(np.asarray(group)[idx].mean(axis=1))
    return np.quantile(np.mean(estimates,axis=0),[.025,.975],method='linear').tolist()


def summarize(rows):
    domains={}
    by_metric={k:[] for k in METRICS}
    for domain in CAPS:
        ordered=names(domain)
        block={}
        for arm in ARMS:
            found=[rows[arm,k] for k in ordered if (arm,k) in rows]
            done=[r for r in found if r['completed']]
            block[arm]=dict(planned=N,missing=[k for k in ordered if (arm,k) not in rows],
                finished=len(done),timeouts=sum(r['stop']=='timeout' for r in found),
                eos=sum(r['stop']=='eos' for r in done),token_limit=sum(r['stop']=='token_limit' for r in done),
                empty=sum(r['empty'] for r in done),completed_tokens=sum(r['tokens'] for r in done),
                success_per_planned=sum(r['strict'] for r in done)/N,
                scores_on_finished={k:sum(r[k] for r in done) for k in METRICS},
                time_to_strict_s=[r['response_s'] for r in done if r['strict']],
                ttft_p50_p95_s=np.quantile([r['ttft_s'] for r in done],[.5,.95]).tolist() if done else None)
        pairs=[k for k in ordered if all(rows.get((a,k),{}).get('completed') for a in ARMS)]
        block['paired_finished']=pairs
        block['shared_minus_dp6']={}
        for metric in METRICS:
            delta=[int(rows[ARMS[1],k][metric])-int(rows[ARMS[0],k][metric]) for k in pairs]
            by_metric[metric].append(delta)
            block['shared_minus_dp6'][metric]=dict(delta=sum(delta)/len(delta) if delta else None,
                                                   ci95=interval([delta]))
        domains[domain]=block
    macro={k:dict(delta=sum(sum(x)/len(x) for x in groups)/len(groups) if all(groups) else None,
                  ci95=interval(groups)) for k,groups in by_metric.items()}
    return domains,macro


def run(tokenizer_path,base,seals,plans,queue):
    check(digest(Path(__file__).with_name('quality.lock.json').read_bytes())==LOCK,'quality lock')
    approved=json.loads(seals.read_bytes())
    check(len(approved)==6,'six generation seals')
    packages={}
    all_tasks={}
    outputs={}
    for arm,domain in ORDER:
        key=f'Q-main-generation-{arm}-{domain}'
        manifest=(plans/f'manifest-{arm}-{domain}.json').read_bytes()
        packages[key],tasks,outputs[arm,domain]=collect(manifest,queue/key,arm,domain,approved)
        for t in tasks:
            all_tasks[arm,t['case_id']]=t
    refs=references(base,'sealed')
    tok=tokenizer(tokenizer_path)
    for (arm,k),task in all_tasks.items():
        req,ref=refs[k]
        check(all(task[field]==value for field,value in req.items()) and ref['domain']==task['domain'],'lock')
    rows={}
    for (arm,domain),records in outputs.items():
        for row,sha in records:
            k=row['case_id']
            record=evaluate(row,*refs[k],tok,base,arm,mode='main')
            if record['completed']:
                steps=row['step_s']
                check(all(np.isfinite(s) and s>=0 for s in steps),'step latency')
                record.update(decode_s=row['decode_s'],decoded_tokens=len(steps),
                              step_p50_p95_s=np.quantile(steps,[.5,.95]).tolist() if steps else None)
            rows[arm,k]=dict(record,receipt_sha256=sha)
    domains,macro=summarize(rows)
    return dict(stage='main',lock_sha256=LOCK,packages=packages,rows=list(rows.values()),
                domains=domains,equal_weight_macro_completed_pairs=macro)


if __name__=='__main__':
    print(json.dumps(run(*map(Path,sys.argv[1:])),indent=2,allow_nan=False))

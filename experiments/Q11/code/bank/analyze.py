"""Aggregate existing B receipts. No model, dataset or network access."""
from pathlib import Path
import argparse
import hashlib
import itertools
import json
import math
import numpy as np

ROOT = Path(__file__).resolve().parent
RUNNER = 'b979669aef56253207dc18708df7d25a83c283f1c0e2c9930bf452ac8393e523'
BASE = '883ed1ee7661f39b1b4a88e13eaa370e77206d79de262e5192fa2fc05b49b05e'
JOBS = [r['id'] for r in json.loads((ROOT/'queue.json').read_bytes())]
ARMS = [j.split('-')[-1] for j in JOBS[1:6]]
SEEDS = [int(j.split('-')[2]) for j in JOBS[1::5]]
CONTROLS = [a for a in ARMS if a!='live']


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def check(raw, job):
    r = json.loads(raw)
    smoke = job==JOBS[0]
    assert job in JOBS and r['runner']==RUNNER and r['source']==BASE and r['job']==job
    assert r['seed']==(32200 if smoke else int(job.split('-')[2]))
    assert (r['seconds'],r['steps'])==((0,32) if smoke else (600,0))
    assert [v['arm'] for v in r['runs']]==(ARMS if smoke else [job.split('-')[-1]])
    assert r['ended']>r['started'] and r['setup_s']>0
    if smoke:
        assert len({v['order_sha'] for v in r['runs']})==1
    summaries = []
    for v in r['runs']:
        arm, h, ev = v['arm'],v['hist'],v['events']
        assert v['hard_equal'] is True and len(bytes.fromhex(v['sha']))==32
        assert v['steps']>0 and v['labels']==v['steps']*128*128
        assert v['steps']==32 if smoke else v['train_s']>=600
        assert math.isclose(sum(v[k+'_s'] for k in ('train','export','load','check','eval')),v['total_s'])
        assert v['bytes']==sum(v['ledger'].values())==5479167-64*h['shared_tables']+(384 if h['shared_tables'] else 0)
        assert v['ledger']['book']==4*h['stored_vectors'] and v['ledger']['indices']==1572864
        assert h['stored_vectors']==98304-16*h['shared_tables']
        assert 0<h['changed']<=h['addresses']==3145728
        assert 0<=h['multi_group_vectors']<=h['active_vectors']<=h['stored_vectors']
        assert math.isclose(h['multi_group_fraction'],h['multi_group_vectors']/h['active_vectors'])
        assert 2*h['multi_group_vectors']<=h['shared_hits']<=h['addresses']//2
        docs = v['docs']
        ids = [d[0] for d in docs]
        assert ids and ids==sorted(set(ids)) and all(i%11==6 for i in ids)
        assert all(0<y<=c and 0<loss<math.inf for _,y,c,loss in docs)
        assert math.isclose(v['nll'],sum(d[3] for d in docs)/sum(d[1] for d in docs))
        assert math.isclose(v['ppl'],math.exp(v['nll']))
        prev = 0
        masks = []
        for e in ev:
            assert len(e['mask'])==768 and len(e['rollback'])==768
            mask, rollback = (int(e[k],16) for k in ('mask','rollback'))
            assert mask.bit_count()==e['routed']
            assert (mask & ~prev).bit_count()==e['merged']
            assert (prev & ~mask).bit_count()==e['split']
            assert rollback.bit_count()==e['forced'] and not rollback & ~prev and not rollback & mask
            assert e['learned']==e['split']+e['merged']-e['proposed']-e['forced']
            masks.append(mask)
            prev = mask
        assert (not ev if arm=='private' else sum(e['proposed'] for e in ev)==1536)
        assert h['shared_tables']==(0 if arm=='clone' else prev.bit_count())
        if arm in ('random','frozen'):
            assert h['shared_tables']==1536
        grad = max((e['logit_grad'] or 0 for e in ev), default=0)
        if arm in ('live','clone'):
            assert grad>0
        if smoke:
            assert (h['multi_group_vectors']>0)==(arm not in ('private','clone'))
        s = {k:v[k] for k in ('arm','nll','ppl','bytes','sha','params','opt_state_bytes','decoded_bytes',
                               'peak_alloc','steps','labels','train_s','export_s','load_s','eval_s','check_s','total_s')}
        # Descriptive diagnostics only. Last three reviews span 85% to 95%.
        tail = masks[-3:] or [0]
        stable = tail[0]
        for x in tail:
            stable &= x
        s.update(tail_stable_routes=stable.bit_count(),
                 tail_stable_fraction=stable.bit_count()/prev.bit_count() if prev else None,
                 final_routed_residual=ev[-1]['routed_residual'] if ev else None,
                 final_routed_cos=ev[-1]['routed_cos'] if ev else None,
                 review_count=len(ev),
                 proposal_residual=next((x['routed_residual'] for x in ev if x['proposed']),None),
                 proposal_cos=next((x['routed_cos'] for x in ev if x['proposed']),None))
        s.update(h, seed=r['seed'], job=job, receipt_sha=sha(raw), setup_s=r['setup_s'],
                 job_wall_s=r['ended']-r['started'], labels_s=v['labels']/v['train_s'],
                 max_logit_grad=grad, end_routed=prev.bit_count(),
                 address_change=h['changed']/h['addresses'], saved=5479167-v['bytes'],
                 residual=ev[-1]['residual'] if ev else None,
                 cos=ev[-1]['cos'] if ev else None,
                 **{k:sum(e[k] for e in ev) for k in ('learned','forced','merged','split')})
        summaries.append(s)
    return summaries, r


def delta(x):
    return np.expm1(x)*100


def compare(losses, targets, controls=CONTROLS):
    # shape (seeds,docs,controls). Paired resamples at both levels.
    s,d,k = losses.shape
    rng = np.random.default_rng(32290)
    seed_nll = losses.sum(1)/targets.sum()
    observed = seed_nll.mean(0)
    rep = {q:[] for q in ('seed','article','joint')}
    for _ in range(40):
        u = rng.multinomial(s,np.full(s,1/s),500)/s
        v = rng.multinomial(d,np.full(d,1/d),500)
        doc_draw = np.einsum('bd,sdk->bsk',v,losses)/(v@targets)[:,None,None]
        rep['seed'].append(u@seed_nll)
        rep['article'].append(doc_draw.mean(1))
        rep['joint'].append(np.einsum('bs,bsk->bk',u,doc_draw))
    draws = {k:delta(np.concatenate(x)) for k,x in rep.items()}
    sign = np.asarray(list(itertools.product((-1,1),repeat=s)))
    p = ((sign@seed_nll/s)<=observed+1e-14).mean(0)
    rank = p.argsort()
    holm = np.empty_like(p)
    holm[rank] = np.minimum(1,np.maximum.accumulate(p[rank]*np.arange(k,0,-1)))
    return {a:dict(delta_pct=float(delta(observed[j])),
                   per_seed_pct=delta(seed_nll[:,j]).tolist(),
                   intervals_pct={q:np.quantile(v[:,j],[.025,.975]).tolist() for q,v in draws.items()},
                   upper_pct=float(np.quantile(draws['joint'][:,j],.9875)),
                   p_sign=float(p[j]), p_holm=float(holm[j])) for j,a in enumerate(controls)}


def aggregate(receipts, count, *, missing_random=False):
    assert count in (3,4)
    rows, seen = [], {}
    template = None
    for job in JOBS[1:1+5*count]:
        if missing_random and job=='q11-b-32207-random':
            assert count==3 and job not in receipts
            continue
        summary,r = check(receipts[job],job)
        v = r['runs'][0]
        docs = v['docs']
        key = [r['data'],[d[:3] for d in docs]]
        if template is None:
            template = key
        assert template==key
        seen[r['seed'],v['arm']] = np.array([d[3] for d in docs])
        rows.extend(summary)
    targets = np.array([d[1] for d in template[1]])
    paired = {a:[s for s in SEEDS[:count] if (s,a) in seen] for a in ARMS}
    values = {a:np.stack([seen[s,a] for s in paired[a]]) for a in ARMS}
    if missing_random:
        # Explicit descriptive analysis of incomplete matrix. Exclude missing
        # seed from both sides of this one comparison, never impute it.
        comparisons = {}
        for a in CONTROLS:
            diff = np.stack([seen[s,'live']-seen[s,a] for s in paired[a]])
            comparisons.update(compare(diff[:,:,None],targets,[a]))
        ordered = sorted(comparisons.values(),key=lambda x:x['p_sign'])
        bound = 0.
        for i,c in enumerate(ordered):
            bound = min(1.,max(bound,(4-i)*c['p_sign']))
            c['p_holm'] = bound
    else:
        comparisons = compare(np.stack([values['live']-values[a] for a in CONTROLS],2),targets)
    for a,c in comparisons.items():
        c['seeds'] = paired[a]
        c['paired_live_ppl'] = math.exp(sum(seen[s,'live'].sum() for s in paired[a])/len(paired[a])/targets.sum())
    live = [r for r in rows if r['arm']=='live']
    mechanism = all(r['learned']>0 and r['multi_group_vectors']>0 for r in live)
    matched = all(max(x[k],y[k])/min(x[k],y[k])<=tol
                  for x in live for y in rows if x['seed']==y['seed']
                  for k,tol in [('bytes',1.02),('total_s',1.05)])
    quality = all(c['delta_pct']<=-1 and c['upper_pct']<0 for c in comparisons.values())
    economy = all(r['saved']/5479167>=.0025 for r in live) and comparisons['private']['upper_pct']<=.5
    return dict(seeds=SEEDS[:count],rows=rows,comparisons=comparisons,docs=len(targets),
                targets=int(targets.sum()),data=template[0],mechanism=mechanism,matched=matched,
                complete=not missing_random,
                quality_signal=quality and matched and mechanism if not missing_random else None,
                economy_signal=economy and matched and mechanism if not missing_random else None,
                ppl={a:math.exp(x.sum()/len(x)/targets.sum()) for a,x in values.items()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('directory',type=Path,help='directory with original <job>.json receipts')
    parser.add_argument('--count',type=int,choices=(0,3,4),default=3)
    args = parser.parse_args()
    assert sha((ROOT/'run.py').read_bytes())==RUNNER
    raw = {j:(args.directory/(j+'.json')).read_bytes() for j in JOBS[:1+5*args.count]}
    smoke, _ = check(raw[JOBS[0]],JOBS[0])
    result = dict(smoke=smoke)
    if args.count:
        result['primary'] = aggregate(raw,3)
    if args.count==4:
        result['extended'] = aggregate(raw,4)
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__=='__main__':
    main()

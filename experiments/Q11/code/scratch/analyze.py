"""Offline only. No token files or model code. Decode masks only with a closed inventory."""
import argparse, base64, hashlib, itertools, json, math, zlib
from pathlib import Path
import numpy as np

here = Path(__file__).resolve().parent
arms = ('private','scalar','postvq')
def sha(raw):
    return hashlib.sha256(raw).hexdigest()

def gain(x):
    return -100*np.expm1(x)

def paired(delta,n,primary):
    # Rows = independent training seeds. Columns = SAME articles in all rows.
    k,m = delta.shape
    observed = delta.sum(1)/n.sum()
    rng = np.random.default_rng(110321)
    stats = []
    for _ in range(100):
        a = rng.integers(0,m,size=(200,m))
        b = rng.integers(0,k,size=(200,k))
        per_seed = delta[:,a].sum(2).T/n[a].sum(1)[:,None]
        stats.append(np.stack([observed[b].mean(1),per_seed.mean(1),
                               np.take_along_axis(per_seed,b,axis=1).mean(1)]))
    tails = .0125 if primary else .025
    ci = np.quantile(gain(np.concatenate(stats,axis=1)),[tails,1-tails],axis=1)
    d = dict(gain_pct=float(gain(observed.mean())),by_seed_pct=gain(observed).tolist(),
             wins=int(sum(observed<0)),coverage=1-2*tails,
             bootstrap_pct={name:ci[:,i].tolist() for i,name in enumerate(('seed','article','joint'))
                            if k>1 or i==1})
    if primary:
        signs = itertools.product((-1,1),repeat=k)
        d['p'] = sum((observed*s).sum()<=observed.sum() for s in signs)/2**k
    return d

def summarize(rows,n,h,rule):
    primary = h==1200 and rule=='terminal'
    seeds = sorted({s for s,a in rows if all((s,b) in rows for b in arms)})
    losses = {a:np.array([rows[s,a][rule] for s in seeds]) for a in arms}
    ppl = {a:math.exp(x.sum()/(len(seeds)*n.sum())) for a,x in losses.items()}
    comparisons = {a:paired(losses['private']-losses[a],n,primary) for a in arms[1:]}
    if primary:
        x,y = sorted(comparisons.values(),key=lambda c:c['p'])
        x['p_holm'] = min(1,2*x['p'])
        y['p_holm'] = max(y['p'],x['p_holm'])
    return dict(horizon=h,rule=rule,seeds=seeds,ppl=ppl,comparisons=comparisons,
                practical=all(x['gain_pct']>=1 for x in comparisons.values()))

def validate(r,job,spec,digests):
    assert r['job']==job and r['spec']==spec
    if spec['seed']==32123:
        digests=dict(digests,runner=sha((here/'run5.py').read_bytes()),jobs=sha((here/'jobs5.json').read_bytes()))
    assert all(r[k]==v for k,v in digests.items())
    assert [x['arm'] for x in r['runs']]==spec['arms']
    for x in r['runs']:
        curve = x['curve']
        assert len(curve)==3 and curve[0]['step']<curve[1]['step']<curve[2]['step']==x['steps']
        assert x['labels']==x['steps']*16384
        assert 0<x['original_starts']<=x['labels']
        assert all(c['hard_equal'] and math.isfinite(c['nll']) for c in curve)
        assert x['best']==min(range(3),key=lambda i:curve[i]['nll'])
        assert x['bytes']==sum(x['ledger'].values())==5479167
        assert x['train_s']>=spec['seconds'] and x['selected_s']>=x['train_s']
        if spec['steps']:
            assert x['steps']==spec['steps']
        if x['arm']=='postvq':
            assert 0<x['dense_steps']<curve[0]['step']
        if spec['confirm']:
            assert x['panel']==sha((here/'panel.json').read_bytes())
            assert 'sealed' in x and 'mock' not in x
        else:
            assert 'sealed' not in x and 'mock' in x

def unpack(x,docs):
    blob = x['sealed']
    raw = zlib.decompress(base64.b64decode(blob['payload'],validate=True))
    assert sha(raw)==blob['sha']
    scores = json.loads(raw)
    selected = {rule:x['curve'][j]['sha'] for rule,j in [('terminal',2),('best',x['best'])]}
    assert set(scores)==set(selected.values())
    for items in scores.values():
        assert [(i,y) for i,y,c,l in items]==[(d['id'],d['tokens']-1) for d in docs]
        assert all(y<=c<=4*y and math.isfinite(l) and l>0 for i,y,c,l in items)
    return {k:np.array([p[-1] for p in scores[v]]) for k,v in selected.items()},[r[2] for r in next(iter(scores.values()))]

def metrics(r,x,filename):
    c,b = x['curve'],x['best']
    z = {k:x[k] for k in ('arm','steps','labels','original_starts','dense_steps','order_sha',
             'train_s','convert_s','selected_s','total_s','score_s','bytes','params_initial','params',
             'decoded_bytes','peak_alloc','opt_state_bytes')}
    z.update(end_utc=r["end_utc"],best_index=b,path=filename,seed=r['spec']['seed'],horizon=r['spec']['seconds'],elapsed_s=r['elapsed_s'],
             setup_s=r['setup_s'],code_s=x['labels']/x['train_s'],starts_s=x['original_starts']/x['train_s'],
             dev_terminal=math.exp(c[-1]['nll']),dev_best=math.exp(c[b]['nll']),
             dev_nll=[p['nll'] for p in c],train_trace=x['trace'],probe=x['history'],
             checkpoint_steps=[p['step'] for p in c],churn=[p['churn'] for p in c],
             relative_update=[p['relative_update'] for p in c[1:]],
             usage={k:v for k,v in c[-1]['hist'].items() if k!='global_hist'},
             export_s=sum(p['export_s'] for p in c),load_s=sum(p['load_s'] for p in c),
             dev_s=sum(p['eval_s'] for p in c))
    return z

CLEARANCE = Path('research-run/gpu/evidence/a-clearance.json')
CLEARANCE_SHA = 'a2b7391b9c02874bf0d85b2ef36c2bc7169c76e494ae0a5b37393c7fd9f511d0'

def check_closure(root,files,missing,clearance):
    raw = (root/CLEARANCE).read_bytes()
    if sha(raw)!=CLEARANCE_SHA or clearance!=json.loads(raw):
        raise ValueError('Missing or altered operator clearance')
    if (clearance['authority']!='gpu' or clearance['allocation_final'] is not True
            or clearance['pending']!=[] or clearance['failed']!=[]
            or clearance['missing_required']!=[] or missing
            or len(files)!=51 or sorted(files)!=sorted(clearance['received'])):
        raise ValueError('Incomplete or unconfirmed allocation')

def analyze(root,inventory):
    if inventory['closed'] is not True or inventory['missing']!=[]:
        raise ValueError('Inventory is not closed')
    jobs = {**json.loads((here/'jobs.json').read_bytes()),**json.loads((here/'jobs5.json').read_bytes())}
    missing = [j for j in list(jobs)[:37] if j not in inventory['files']]
    assert missing==inventory['missing']
    check_closure(root,[*inventory['files'],*inventory['mechanism']],missing,inventory.get('clearance'))
    aux = json.loads((here/'mechanism-jobs.json').read_bytes())
    for section,plan in [('files',jobs),('mechanism',aux)]:
        for job,item in inventory[section].items():
            raw = (root/item['path']).read_bytes()
            if job not in plan or sha(raw)!=item['sha'] or json.loads(raw)['job']!=job:
                raise ValueError('Incorrect receipt for '+job)
    docs = json.loads((here/'panel.json').read_bytes())['docs']
    n = np.array([d['tokens']-1 for d in docs])
    digests = dict(runner=sha((here/'run.py').read_bytes()),jobs=sha((here/'jobs.json').read_bytes()),
        source='883ed1ee7661f39b1b4a88e13eaa370e77206d79de262e5192fa2fc05b49b05e',
        recipe='e39b5a192062792e1dbe8d0414125918a0b99912cbca98b1937d2564467216cd')
    matrix,runs,matched,ledger = {},[],[],{}
    codes,metadata = None,None
    verified = {}
    for job,item in inventory['files'].items():
        raw = (root/item['path']).read_bytes()
        assert sha(raw)==item['sha']
        r = json.loads(raw)
        validate(r,job,jobs[job],digests)
        if metadata is None:
            metadata = r['data']
        assert r['data']==metadata
        verified[job] = r
    for job,r in verified.items():
        if job=='a11-dev':
            continue
        x, = r['runs']
        z = metrics(r,x,inventory['files'][job]['path'])
        h,a,s = z['horizon'],z['arm'],z['seed']
        assert ledger.setdefault(a,x['ledger'])==x['ledger']
        if not h:
            matched.append(z)
            continue
        scores,c = unpack(x,docs)
        if codes is None:
            codes = c
        assert codes==c
        m = matrix.setdefault(h,{})
        assert (s,a) not in m
        m[s,a] = scores
        z.update({rule:math.exp(v.sum()/n.sum()) for rule,v in scores.items()})
        runs.append(z)
    cells = []
    for h,m in sorted(matrix.items()):
        if any(all((s,a) in m for a in arms) for s,_ in m):
            cells.extend(summarize(m,n,h,rule) for rule in ('terminal','best'))
    for z in runs:
        z['paired'] = all((z['seed'],a) in matrix[z['horizon']] for a in arms)
    for s in set(z['seed'] for z in matched):
        assert len(set((z['order_sha'],z['original_starts']) for z in matched if z['seed']==s))==1
    mechanism = []
    for job,item in inventory.get('mechanism',{}).items():
        raw = (root/item['path']).read_bytes()
        assert sha(raw)==item['sha']
        r = json.loads(raw)
        assert r['job']==job and r['data']==metadata
        assert r['spec']==json.loads((here/'mechanism-jobs.json').read_bytes())[job]
        assert r['runner']==sha((here/'mechanism.py').read_bytes())
        s,v = r['spec']['seed'],r['spec']['variant']
        x, = r['runs']
        assert x['arm']=='private' and 'sealed' not in x
        assert x['ledger']==ledger['private'] and all(y['hard_equal'] for y in x['curve'])
        peer, = [z for z in matched if z['arm']=='private' and z['seed']==s]
        for key in ('steps','order_sha','original_starts','bytes'):
            assert peer[key]==x[key]
        assert r['cfg']['addr']==(0 if v=='coords' else 1)
        assert r['cfg']['scale']==(0 if v=='books' else .125)
        r['spec']['seconds']=0
        x['score_s']=0
        z = metrics(r,x,item['path'])
        z.update(frozen=v,penalty_pct=100*(z['dev_terminal']/peer['dev_terminal']-1))
        mechanism.append(z)
    return dict(mechanism=mechanism,cells=cells,runs=runs,matched=matched,ledger=ledger,metadata=metadata,
                articles=len(docs),targets=int(n.sum()),codes=sum(codes))

if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('inventory',type=Path)
    p.add_argument('out',type=Path)
    a = p.parse_args()
    result = analyze(a.root,json.loads(a.inventory.read_bytes()))
    a.out.write_bytes((json.dumps(result,indent=1,allow_nan=False)+'\n').encode())

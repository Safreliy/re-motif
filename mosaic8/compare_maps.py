"""Exploratory analysis. Run from the repository root with NumPy and the downloaded release assets."""
from pathlib import Path
import tarfile,io,json,hashlib
import numpy as np
from collections import defaultdict
blob = (Path(__file__).resolve().parent / 'results' / 'test_ce.tar.gz').read_bytes()
f=tarfile.open(fileobj=io.BytesIO(blob))
files={}
for member in f:
    if member.name.startswith('ce/official/'):
        files[member.name.split('/')[-1]]=f.extractfile(member).read()
runs=json.loads(files['swap.json'])['runs']
def interval(d,groups):
    _,g=np.unique(groups,return_inverse=True)
    totals=np.bincount(g,weights=d)
    n=np.bincount(g)
    rng=np.random.default_rng(808)
    v=[]
    for _ in range(100):
        sel=rng.integers(0,len(n),(200,len(n)))
        v.extend(totals[sel].sum(1)/n[sel].sum(1))
    return np.quantile(v,[.025,.975])
def show(name,d,groups):
    print(name, 'delta and 95% CI',*[round(float(i),6) for i in [d.mean(),*interval(d,groups)]], 'W/L/ties',sum(d>1e-9),sum(d< -1e-9),sum(abs(d)<=1e-9))
for domain,variant,controls in [('pg','pg5r_both_contrast',['base','pg7_lora','pg5r_random_gain_contrast','pg5r_gain_contrast','pg5r_address_contrast']), ('fiqa','fiqa12_axes',['base','fiqa11r_lora','fiqa12_axes_random','fiqa12_axes_only','fiqa12_scale'])]:
    data=defaultdict(dict)
    for run in runs.values():
        k=(run.get('variant') or 'ce_base')[3:]
        if k not in controls+[variant]:continue
        entry=run['results'][domain]
        raw=files[entry['ranks']]
        assert hashlib.sha256(raw).hexdigest()==entry['ranks_sha256']
        rows={r['id']:r for r in map(json.loads,raw.splitlines())}
        if not data:ids=sorted(rows)
        assert sorted(rows)==ids
        data[k][run['seed']]=[rows[i]['ndcg10'] for i in ids]
    for k,v in data.items(): assert len(v)==(1 if k=='base' else 3)
    avg={k:np.mean(list(v.values()),axis=0) for k,v in data.items()}
    groups=np.array([rows[i]['family'] if domain=='pg' else i for i in ids])
    print(domain,len(ids),len(set(groups)))
    for k in controls:show(variant+' vs '+k,avg[variant]-avg[k],groups)
    if domain=='pg':
        delta=avg[variant]-avg['base']
        lang=np.array([rows[i]['lang'] for i in ids])
        for l in ('ru','en'):
            take=lang==l
            show(l,delta[take],groups[take])
        assert [i[:-3] for i in ids if i.endswith('-en')]==[i[:-3] for i in ids if i.endswith('-ru')]
        show('difference EN minus RU',delta[lang=='en']-delta[lang=='ru'],groups[lang=='en'])
        equal=np.array([delta[groups==g].mean() for g in np.unique(groups)])
        show('equal topic weights',equal,np.unique(groups))
        drop=[delta[groups!=g].mean() for g in np.unique(groups)]
        print('leave one topic out',min(drop),max(drop))

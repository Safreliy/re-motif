"""Copy into W. On hold only, substitute inherited Q by its precursor before adaptation."""
from pathlib import Path
import json
import sys
from trainer import (model,torch,protocol,score,subset,query,cross_entropy,digest,
                     environment,save,tasks,np)


def fit(m,t,x,y,n):
    with torch.no_grad():
        features = m.features(x,t)
    h = m.head(t)
    opt = torch.optim.AdamW(h.parameters(),lr=.01,fused=True)
    for _ in range(n):
        opt.zero_grad(set_to_none=True)
        cross_entropy(h(features),y).backward()
        opt.step()


def evaluate(r):
    assert r['phase']=='hold' and r['pos']==2 and r['mode']=='cum'
    t,k,s = r['task'],r['k'],r['seed']
    assert t in ('c10','c11')
    parent = r['parent']+'.pt'
    assert digest(parent)==r['parent_sha']
    assert digest(r['name']+'.npz')==r['npz_sha']
    d = torch.load(parent,map_location='cpu',weights_only=True)
    m = model.restore(d['model']).cuda().eval()
    rows = protocol.ids(tasks,t,k,s)
    x,y,ids = subset(t,rows)
    q,lbl,qids = query(t,'hold')
    if 'source' in getattr(m,'versions',{}):
        m.bootstrap_bn()
    m.add_task(t,len(rows),protocol.adapt_seed(t,s))
    initial = {a:b.clone() for a,b in m.head(t).state_dict().items()}
    roots = m.tasks[t]['map']
    inherited = sorted(set(v for v in roots if v>=48))
    assert len(inherited)<=1
    events = []
    m.trace = lambda e: events.append(e['ids'][2].detach())
    fit(m,t,x,y,r['probe'])
    m.trace = None
    called = torch.cat(events).tolist()
    assert called==roots
    original,acc = score(m,t,q,lbl)
    with np.load(r['name']+'.npz',allow_pickle=False) as npz:
        assert np.array_equal(ids,npz['support_id']) and np.array_equal(qids,npz['ids'])
        assert np.array_equal(original,npz['logits'][0])
    result = {k:r[k] for k in ('name','seed','recipe','inner','task','order','parent','k')}
    result.update(original=acc,sites=len(roots),inherited_sites=0,refit=acc,fixed=acc,
                  changes_refit=0,changes_fixed=0)
    if inherited:
        typ, = inherited
        pred = m.defs[typ]['parent']
        assert m.defs[typ]['born']==r['history'][0]
        # Compile the ancestor in all slots so numerical kernels stay identical.
        m._set(t,[pred if v==typ else v for v in roots])
        fixed,fa = score(m,t,q,lbl)
        m.head(t).load_state_dict(initial)
        fit(m,t,x,y,r['probe'])
        refit,ra = score(m,t,q,lbl)
        result.update(type_id=typ,precursor=pred,inherited_sites=called.count(typ),
                      refit=ra,fixed=fa,
                      changes_refit=int((refit.argmax(1)!=original.argmax(1)).sum()),
                      changes_fixed=int((fixed.argmax(1)!=original.argmax(1)).sum()))
    return result


if __name__=='__main__':
    plan = Path(sys.argv[1])
    environment(plan)
    jobs = json.loads(plan.read_bytes())
    results = []
    for source in jobs['plans']:
        for p in sorted(Path(source).glob('*.json')):
            row = json.loads(p.read_bytes())
            if row.get('mode')=='cum' and row.get('pos')==2 and row['method']=='growth':
                results.append(evaluate(row))
    assert results
    save(plan.with_suffix('.json'),results)
    print(len(results),'verified, inherited',sum(bool(r['inherited_sites']) for r in results))

"""Predeclared descriptive probe replay, only after freeze. Copy to W."""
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


def source_roots(m,roots,history):
    bases, links = [], []
    for slot,q in enumerate(roots):
        chain = []
        while q>=48:
            spec = m.defs[q]
            if spec['born'] not in history or not 32<=spec['parent']<q:
                raise ValueError('invalid genealogy')
            chain.append([q,spec['born']])
            q = spec['parent']
        if chain:
            links.append(dict(slot=slot,lineage=chain,source=q))
        bases.append(q)
    if bases!=m.tasks['source']['map']:
        raise ValueError('rewound program differs from source')
    return bases,links


def evaluate(r):
    assert r['phase']=='test' and r['mode']=='cum' and 2<=r['pos']<=8
    assert r['method']=='growth' and r['k']==20
    t,k,s = r['task'],r['k'],r['seed']
    assert t in protocol.orders()[0]
    parent = r['parent']+'.pt'
    assert digest(parent)==r['parent_sha']
    assert digest(r['name']+'.npz')==r['npz_sha']
    d = torch.load(parent,map_location='cpu',weights_only=True)
    m = model.restore(d['model']).cuda().eval()
    assert list(m.tasks)==['source']+r['history']
    rows = protocol.ids(tasks,t,k,s)
    x,y,ids = subset(t,rows)
    if 'source' in m.versions:
        m.bootstrap_bn()
    m.add_task(t,len(rows),protocol.adapt_seed(t,s))
    initial = {a:b.clone() for a,b in m.head(t).state_dict().items()}
    roots = m.tasks[t]['map']
    bases,links = source_roots(m,roots,r['history'])
    events = []
    m.trace = lambda e: events.append(e['ids'][2].detach())
    fit(m,t,x,y,r['probe'])
    m.trace = None
    assert torch.cat(events).tolist()==roots
    q,lbl,qids = query(t,'test')
    original,acc = score(m,t,q,lbl)
    with np.load(r['name']+'.npz',allow_pickle=False) as z:
        assert np.array_equal(ids,z['support_id']) and np.array_equal(qids,z['ids'])
        assert np.array_equal(original,z['logits'][0])
        assert np.array_equal(lbl.cpu().numpy(),z['labels'])
    result = {key:r[key] for key in ('name','seed','recipe','inner','task','order',
                                     'parent','parent_sha','npz_sha','k','pos')}
    result.update(original=acc,sites=len(roots),inherited_sites=len(links),links=links)
    # Keep all pairs, including no-op cases. The query never controls selection.
    if links:
        m._set(t,bases)
        fixed,fa = score(m,t,q,lbl)
        m.head(t).load_state_dict(initial)
        fit(m,t,x,y,r['probe'])
        refit,ra = score(m,t,q,lbl)
    else:
        fixed,fa,refit,ra = original,acc,original,acc
    predictions = np.stack([a.argmax(1) for a in (original,fixed,refit)]).astype(np.uint8)
    result.update(refit=ra,fixed=fa,
                  changes_refit=int((predictions[2]!=predictions[0]).sum()),
                  changes_fixed=int((predictions[1]!=predictions[0]).sum()),
                  predictions=predictions.tobytes().hex())
    return result


if __name__=='__main__':
    plan = Path(sys.argv[1])
    environment(plan)
    jobs = json.loads(plan.read_bytes())
    results = []
    for source in jobs['plans']:
        for p in sorted(Path(source).glob('*.json')):
            row = json.loads(p.read_bytes())
            if (row.get('mode')=='cum' and 2<=row['pos']<=8 and row['method']=='growth'
                and row['k']==20 and row['seed'] in jobs['seeds'] and row['order'] in jobs['orders']):
                results.append(evaluate(row))
    assert len(results)==jobs['expected']
    save(plan.with_suffix('.json'),results)
    print(len(results),'verified, inherited',sum(bool(r['inherited_sites']) for r in results))

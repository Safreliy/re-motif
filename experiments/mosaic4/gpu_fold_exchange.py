"""Separate learned scalar tables from placement preferences on held-out source tasks."""
from pathlib import Path
import json

import torch
import data
import graph
import graph_fold as fold
import library
import search


def load(path,digest):
    assert fold.sha256(Path(path).read_bytes()).hexdigest()==digest
    return torch.load(path,map_location='cpu',weights_only=True)


def state(folder,i):
    rec=json.loads((folder/f'{i:05d}.json').read_bytes())
    s=load(rec['source'],rec['source_sha'])
    assert fold.table_sha(s['w'])==rec['table_sha']
    return rec,s


@torch.no_grad()
def run(bank,manifest,take,config):
    folder=Path(config['root'])
    reference=Path(config['reference'])
    assert reference.name in ('z40','z41')
    previous=Path('z42' if reference.name=='z40' else 'z43')
    plan=fold.read_plan(manifest)
    count=0
    for idx in range(300):
        a,b=50+2*idx,51+2*idx
        static,st=state(reference,a)
        grow,gr=state(reference,b)
        keys=('task','mode','seed','support','k','block','query_sha','support_sha','adapt_seed','plan_sha','split')
        row={key:static[key] for key in keys}
        assert all(grow[key]==v for key,v in row.items())
        assert static['method']=='fold_static' and grow['method']=='fold_grow'
        assert row['plan_sha']==fold.EXPECTED
        task,seed,k,rep=row['task'],row['seed'],row['k'],row['support']
        assert task in plan['blocks'][row['block']]['recipients']
        t=plan['tasks'][task]
        support=t['support'][str(k)][str(rep)]
        assert row['adapt_seed']==data.adapt_seed(task,seed,rep)
        assert row['support_sha']==fold.hash_rows(support) and row['query_sha']==fold.hash_rows(t['query'])
        x,y=take(bank,manifest[task],support)
        q,r=take(bank,manifest[task],t['query'])
        assert len(st['lib'])==64 and gr['lib'][:64]==st['lib']
        assert gr['w'].shape==st['w'].shape
        _,rw=library.randomize(gr['lib'],gr['w'],seed)
        assert torch.equal(rw[:,-1],gr['w'][:,-1])
        rng=rw[:,:-1].norm(dim=1)
        norm=gr['w'][:,:-1].norm(dim=1)
        assert torch.allclose(rng,norm,rtol=1e-5,atol=1e-6)
        err=float((rng-norm).abs().max())
        for j,(tag,src,weights,lib,table) in enumerate((
                ('grow_random',grow,grow,gr['lib'],rw),
                ('grow_static',grow,static,gr['lib'],st['w']),
                ('static_grow',static,grow,st['lib'],gr['w']))):
            i=3*idx+j
            graph.validate(lib,table)
            rec=dict(row,method='fold_'+tag,source=src['source'],source_sha=src['source_sha'],
                     weights=weights['source'],weights_sha=weights['source_sha'],table_sha=fold.table_sha(table),
                     norm_err=err if j==0 else None,bias_exact=True if j==0 else None)
            if fold.saved(folder,i,rec):
                continue
            maps=[library.make_map(lib,row['adapt_seed']*1009+m,row['mode']) for m in range(32)]
            rec['maps_sha']=fold.sha256(json.dumps(maps,sort_keys=True).encode()).hexdigest()
            matched=json.loads((previous/f'{2*idx+int(j!=2):05d}.json').read_bytes())
            assert matched['maps_sha']==rec['maps_sha'] and matched['source_sha']==rec['source_sha']
            w=table.cuda()
            torch.cuda.reset_peak_memory_stats()
            tick=fold.clock()
            g,h,log=search.adapt(lib,w,x,y,5,row['adapt_seed'],row['mode'],32,batch=256,pack=8,reg=.1)
            fit=fold.clock()-tick
            pred=graph.predict(search.features(lib,w,[g],q)[0],h).argmax(1)
            elapsed=fold.clock()-tick
            assert g==maps[log['winner']] and torch.isfinite(h).all()
            assert fold.table_sha(w)==rec['table_sha']
            log.update(fit_s=fit,eval_s=elapsed-fit,peak_bytes=torch.cuda.max_memory_allocated())
            rec.update(seconds=elapsed,log=log,n=len(r),correct=int((pred==r).sum()),pred=pred.tolist())
            fold.save(folder,i,dict(lib=lib,w=w.cpu(),map=g,head=h.cpu()),rec)
            count+=1
    return dict(count=count,total=900)

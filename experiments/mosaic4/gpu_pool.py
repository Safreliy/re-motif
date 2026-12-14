"""Pooling controls with identical 48 scalar channels per patch, plus a raw patch control."""
from pathlib import Path
import torch
import graph
import graph_fold as fold
import library
import search
import data
from gpu_fold_exchange import state


def projection(device):
    h=torch.tensor([[1,1,1,1],[1,-1,1,-1],[1,1,-1,-1],[1,-1,-1,1]],
                   device=device,dtype=torch.float32)*.5
    index=(torch.arange(4,device=device)[:,None]+torch.arange(48,device=device)[None,:])%4
    return h[index].transpose(1,2)


def pool(raw,b,m,proj):
    base=raw.reshape(m,b,2,4,2,4,48).mean((3,5)).flatten(2)
    zones=raw.reshape(m,b,4,2,4,2,48).mean((3,5))
    # Quadrant order TL,TR,BL,BR, then the same order for its four subzones.
    parts=zones.reshape(m,b,2,2,2,2,48).transpose(3,4).reshape(m,b,4,4,48)
    projected=(parts*proj).sum(3).flatten(2)
    return {'base':base,'projected':projected,'full':zones.flatten(2)}


def features(lib,w,maps,x,proj):
    engine=graph.Program(lib,maps).to(x.device) if lib else None
    rows=[]
    for chunk in x.split(256):
        b=len(chunk)
        patch=chunk.reshape(1,b,3,8,4,8,4).permute(0,1,3,5,2,4,6).reshape(1,b*64,48)
        raw=engine.scalar(patch,w) if engine else patch
        rows.append(pool(raw,b,len(maps),proj))
    return {k:torch.cat([row[k] for row in rows],dim=1) for k in rows[0]}


@torch.no_grad()
def run(bank,manifest,take,config):
    root=Path(config['root'])
    flat=root.name=='zb0'
    reference=Path('z41' if root.name=='zb2' else 'z40')
    plan=fold.read_plan(manifest)
    proj=projection('cuda')
    count=0
    for i in range(600):
        rec,src=state(reference,50+i)
        if flat and (rec['seed'] or i%2):
            continue
        idx=count if flat else i
        count+=1
        row={k:rec[k] for k in ('method','mode','task','seed','support','k','block','query_sha',
                               'support_sha','plan_sha','split')}
        if flat:
            row.update(method='flat_patch',mode='flat',seed=None)
            lib,w=None,None
        else:
            row.update({k:rec[k] for k in ('source','source_sha','table_sha','adapt_seed')})
            lib,w=src['lib'],src['w'].cuda()
            assert fold.table_sha(w)==row['table_sha']
        if fold.saved(root,idx,row):
            continue
        task=row['task']
        assert task in plan['blocks'][row['block']]['recipients']
        assert row['plan_sha']==fold.EXPECTED
        t=plan['tasks'][task]
        ids=t['support'][str(row['k'])][str(row['support'])]
        assert fold.hash_rows(ids)==row['support_sha'] and fold.hash_rows(t['query'])==row['query_sha']
        x,y=take(bank,manifest[task],ids)
        torch.cuda.reset_peak_memory_stats()
        costs={key:[] for key in ('base','projected','full')}
        tick=fold.clock()
        if not flat:
            key=data.adapt_seed(task,row['seed'],row['support'])
            assert key==row['adapt_seed']
            fit,hold=search.split(y,5)
            maps=[library.make_map(lib,key*1009+j,row['mode']) for j in range(32)]
            for j in range(0,32,8):
                for name,f in features(lib,w,maps[j:j+8],x,proj).items():
                    h=search.ridge(f[:,fit],y[fit],5,.1)
                    scores=graph.predict(f[:,hold],h).argmax(-1)
                    costs[name].extend((scores==y[hold]).sum(1).tolist())
            assert costs['base']==rec['log']['correct']
        joint=fold.clock()-tick
        results={}
        models={}
        for name,scores in costs.items():
            j=None if flat else scores.index(max(scores))
            g=None if flat else maps[j]
            tick=fold.clock()
            f=features(lib,w,[g],x,proj)[name][0]
            head=search.ridge(f,y,5,.1)
            elapsed=fold.clock()-tick
            assert torch.isfinite(head).all()
            models[name]=dict(map=g,head=head)
            d=f.shape[-1]
            results[name]=dict(F=d,head_bits=(d+1)*5*32,pool_bits=2,
                         projection_mac=768 if name=='projected' else 0,
                         winner=j,correct=scores,refit_s=elapsed)
        q,r=take(bank,manifest[task],t['query'])
        for name,m in models.items():
            z=features(lib,w,[m['map']],q,proj)[name][0]
            pred=graph.predict(z,m['head']).argmax(1)
            results[name].update(hits=int((pred==r).sum()),pred=pred.tolist())
            m['head']=m['head'].cpu()
        if not flat:
            assert results['base']['winner']==rec['log']['winner']
            assert results['base']['pred']==rec['pred'] and fold.table_sha(w)==row['table_sha']
        row.update(pool=results,n=len(q),joint_s=joint,peak_bytes=torch.cuda.max_memory_allocated(),
                   seconds=joint+sum(z['refit_s'] for z in results.values()))
        fold.save(root,idx,dict(lib=lib,w=None if flat else w.cpu(),models=models),row)
    assert count==(60 if flat else 600)
    return dict(count=count)

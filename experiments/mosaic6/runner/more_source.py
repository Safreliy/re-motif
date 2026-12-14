"""One source-only update segment per extra task, never accessing old target examples."""
from source import (torch,json,Path,sys,pixels,tasks,model,controls,cross_entropy,
                    atomic_pt,digest,save,now,environment)

def run(job,x,y):
    start=now()
    seed=job['seed']
    first=job['parent']
    tag=job['name']
    for n in range(1,9):
        current=f'{tag}_{n}'
        h=digest(first+'.pt')
        assert h==json.loads(Path(first+'.json').read_bytes())['pt_sha']
        out=Path(current+'.json')
        if out.exists():
            r=json.loads(out.read_bytes())
            assert r['parent_sha']==h and digest(current+'.pt')==r['pt_sha']
            first=current
            continue
        start=now()
        d=torch.load(first+'.pt',map_location='cpu',weights_only=True)
        m=model.restore(d['model']).cuda().eval()
        assert m.inner==job['inner'] and list(m.tasks)==['source'] and d['seed']==seed
        m.anchor()
        shared=[p for k,p in m.named_parameters() if not k.startswith('heads.')]
        opt=torch.optim.AdamW([dict(params=shared,lr=job['lr']),
                              dict(params=m.head('source').parameters(),lr=.003)],fused=True)
        torch.manual_seed(200000+seed*100+n)
        ar=torch.arange(64,device='cuda')
        for _ in range(120):
            ix=torch.randint(len(x),(64,),device='cuda')
            batch=controls.augment(x[ix],None).contiguous()
            opt.zero_grad(set_to_none=True)
            z=m(batch,'source').view(-1,10,5)[ar,y[ix]//5]
            loss=cross_entropy(z,y[ix]%5)
            loss.backward()
            opt.step()
            m.protect(job['strength'])
        fit=now()-start
        out.parent.mkdir(exist_ok=True)
        path=Path(current+'.pt')
        pt=atomic_pt(path,dict(seed=seed,model=m.export()))
        save(out,dict(job,name=current,parent=first,parent_sha=h,pt_sha=pt,
                     seed=seed,batch=64,steps=120,total_source_steps=2000+120*n,
                     fit_s=fit,seconds=now()-start,bytes=path.stat().st_size,loss=loss.item()))
        first=current
        print(current,fit)

if __name__=='__main__':
    plan=Path(sys.argv[1])
    environment(plan)
    groups=[tasks[f'c{i:02}']['fit'] for i in range(10)]
    ids=sum((sum(rows,[]) for rows in groups),[])
    labels=sum(([5*i+j for j,row in enumerate(rows) for _ in row] for i,rows in enumerate(groups)),[])
    x=torch.tensor(pixels()[ids],device='cuda').float()/127.5-1
    y=torch.tensor(labels,device='cuda')
    for job in json.loads(plan.read_bytes())['jobs']:
        run(job,x,y)

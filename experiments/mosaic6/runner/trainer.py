"""One adaptation transaction per row. Never train on query or previous tasks."""
from source import (factory, torch, time, Path, json, sys, tasks, files, sha, digest, atomic_pt,
                    environment, protocol, model, data, controls, save, now, np, cross_entropy)
from functools import lru_cache

@lru_cache(None)
def images(dataset):
    return data.read(files[dataset],dataset)[0]

def subset(task,rows,split='train'):
    ids=np.asarray(sum(rows,[]),dtype=np.int32)
    labels=np.repeat(np.arange(len(rows)),list(map(len,rows)))
    x=images('c10' if task=='c10all' else 'c100')[split][ids]
    return torch.tensor(x,device='cuda').float()/127.5-1,torch.tensor(labels,device='cuda'),ids

@lru_cache(None)
def query(task,phase):
    if phase=='test':
        assert task in protocol.orders()[0]+['c10all']
        return subset(task,json.loads(Path('test.json').read_bytes())[task],'test')
    assert task in ('c10','c11') and phase in ('hold','confirm')
    return subset(task,protocol.ids(tasks,task,20,0,phase))

def load_example(path,task):
    d=torch.load(path,map_location='cpu',weights_only=True)
    m=factory(d['model']['config']['inner']).restore(d['model']).cuda().eval()
    x,y,ids=query(task,d['phase'])
    i=np.arange(len(y)).reshape(len(tasks[task]['classes']),-1)[:,:10].T.reshape(-1)
    return m,x[i],y[i],ids[i]

@torch.no_grad()
def score(m,t,x,y):
    z=torch.cat([m.eval()(v,t) for v in x.split(256)])
    return z.cpu().numpy(),100*(z.argmax(1)==y).sum().item()/len(y)

def adapt(job):
    torch.cuda.reset_peak_memory_stats()
    start=now()
    t,k,s,phase=[job[i] for i in ('task','k','seed','phase')]
    seed=protocol.adapt_seed(t,s)
    rows=protocol.ids(tasks,t,k,s)
    x,y,ids=subset(t,rows)
    parent=job['parent']
    ph=digest(parent+'.pt')
    assert ph==json.loads(Path(parent+'.json').read_bytes())['pt_sha']
    d=torch.load(parent+'.pt',map_location='cpu',weights_only=True)
    m=factory(d['model']['config']['inner']).restore(d['model']).cuda().eval()
    old=[a for a in m.tasks if a!='source']
    assert old==job['history']
    assert d['seed']==s and m.inner==job['inner']
    if job.get("bootstrap_bn"): m.bootstrap_bn()
    m.add_task(t,len(rows),seed)
    h=m.head(t)
    head_sha=sha(b''.join(p.detach().cpu().numpy().tobytes() for p in h.parameters()))
    init=[p.detach().clone() for p in h.parameters()]
    arrays=dict(support_id=ids)
    elapsed=0.
    times,curve,accuracy=[],[],[]
    def evaluate():
        nonlocal elapsed
        begin=now()
        times.append(begin-start-elapsed)
        q,labels,ix=query(t,phase)
        a,b=score(m,t,q,labels)
        arrays.update(ids=ix,labels=labels.cpu().numpy())
        accuracy.append(b)
        curve.append(a)
        elapsed+=now()-begin
    with torch.no_grad():
        features=m.features(x,t)
    opt=torch.optim.AdamW(h.parameters(),lr=.01,fused=True)
    for _ in range(job['probe']):
        opt.zero_grad(set_to_none=True)
        cross_entropy(h(features),y).backward()
        opt.step()
    evaluate()
    proposal_seed=seed+5000
    proposals=m.proposals(t,job['count'],proposal_seed,growth=job['method'] in ('growth','longer'),**{key:job[key] for key in ('placement','rollback') if key in job})
    assert len(set(json.dumps(p,sort_keys=True) for p in proposals))==job['count']
    losses=[]
    rule=job.get('rule','train')
    views=[]
    with torch.no_grad():
        for p in [None]+proposals:
            m.apply_proposal(t,p)
            v=m.features(x,t)
            if rule=='train':
                losses.append(cross_entropy(h(v),y))
            elif rule=='robust':
                from model.loo import losses as per_sample, robust
                losses.append(per_sample(v,y,len(rows)))
            elif rule=='loo':
                from model.loo import score as loo_score
                losses.append(loo_score(v,y,len(rows)))
            else:
                views.append(v)
    if views:
        assert rule in ('refit','fixed')
        u=torch.stack(views)
        train=torch.arange(len(y),device='cuda')%k<4*k//5
        n=len(u) if rule=='refit' else 1
        w,bias=[p.repeat(n,1,1).requires_grad_() for p in init]
        aux=torch.optim.AdamW([w,bias],lr=.01,fused=True)
        inputs=u[:n,train]
        target=y[train].repeat(n)
        for _ in range(job['probe']):
            aux.zero_grad(set_to_none=True)
            outputs=inputs@w.transpose(1,2)+bias
            loss=cross_entropy(outputs.flatten(0,1),target)*n
            loss.backward()
            aux.step()
        with torch.no_grad():
            z=u[:,~train]@w.transpose(1,2)+bias
            losses=cross_entropy(z.transpose(1,2),y[~train].expand(len(u),-1),reduction='none').mean(1)
    else:
        losses=torch.stack(losses)
    raw=[]
    if rule=='robust':
        raw=losses.mean(1).tolist()
        losses=robust(losses,len(rows),job['z'])
    ce=losses.tolist()
    assert np.isfinite(ce).all()
    choice=int(np.argmin(ce))-1
    m.commit_proposal(t,proposals[choice] if choice>=0 else None)
    m.anchor()
    frozen=job['method']=='frozen'
    shared=[p for name,p in m.named_parameters() if not name.startswith('heads.')]
    for p in shared:
        if frozen or (job.get('update')=='bank' and p is not m.bank) or (
            job.get('update')=='mix' and p is m.bank):
            p.requires_grad_(False)
    shared=[p for p in shared if p.requires_grad]
    opt=torch.optim.AdamW([dict(params=shared,lr=job['lr']),dict(params=h.parameters(),lr=.003)],
                          fused=True,capturable=True)
    steps=job['steps']
    b=job['batch']
    schedule=torch.randint(len(y),(steps[-1],b),device='cuda',
                           generator=torch.Generator(device='cuda').manual_seed(seed))
    augment=torch.empty((steps[-1],3,b),device='cuda',dtype=torch.int32)
    rng=torch.Generator(device='cuda').manual_seed(seed+1234567)
    def train_step(batch,target):
        opt.zero_grad(set_to_none=True)
        loss=cross_entropy(m(batch,t),target)
        loss.backward()
        opt.step()
        if not frozen: m.protect(job['strength'])
        return loss
    train_loss=[]
    graph=None
    if job.get('graph'):
        xs=torch.empty((b,3,32,32),device='cuda')
        ys=torch.empty(b,dtype=torch.long,device='cuda')
        stream=torch.cuda.current_stream()

    for a,z in zip(steps,steps[1:]):
        m.train(not frozen and not job['freeze_bn'])
        for i in range(a,z):
            ix=schedule[i]
            batch=controls.augment(x[ix],rng,augment[i]).contiguous()
            if not job.get('graph') or i<5:
                loss=train_step(batch,y[ix])
            else:
                xs.copy_(batch)
                ys.copy_(y[ix])
                if graph is None:
                    graph=torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph,stream=stream):
                        loss=train_step(xs,ys)
                graph.replay()
        train_loss.append(loss.item())
        evaluate()
    arrays['logits']=np.stack(curve)
    matrix={t:accuracy[-1]}
    if t!='c10all':
        for task in old:
            q,labels,ix=query(task,phase)
            with m.recall(task):
                logits,matrix[task]=score(m,task,q,labels)
            arrays['logits_'+task]=logits
            arrays['labels_'+task]=labels.cpu().numpy()
            arrays['ids_'+task]=ix
    if job.get("seal"):
        m.seal(t,job["seal"])
    assert all(np.isfinite(v).all() for v in arrays.values())
    path=Path(job['name'])
    path.parent.mkdir(exist_ok=True,parents=True)
    pt=path.with_suffix('.pt')
    out=path.with_suffix('.npz')
    pt_sha=atomic_pt(pt,dict(model=m.export(),seed=s,k=k,phase=phase))
    assert pt.stat().st_size<=2**21
    tmp=path.with_suffix('.partial')
    with tmp.open('wb') as f:
        np.savez_compressed(f,**arrays)
    tmp.replace(out)
    record=dict(job,parent_sha=ph,pt_sha=pt_sha,npz_sha=digest(out),
                support_sha=sha(json.dumps(rows,separators=(',',':')).encode()),
                head_sha=head_sha,batch_sha=sha(schedule.cpu().numpy().tobytes()),
                aug_sha=sha(augment.cpu().numpy().tobytes()),times=times,accuracy=accuracy,
                matrix=matrix,bytes=pt.stat().st_size,seconds=now()-start,train_loss=train_loss,
                proposals=proposals,proposal_seed=proposal_seed,choice=choice,ce=ce,raw_scores=raw,
                peak=torch.cuda.max_memory_allocated())
    save(path.with_suffix('.json'),record)
    print(path,accuracy,matrix,choice,round(record['seconds'],3))

def warmup(jobs):
    """Warm kernels on disposable synthetic tensors. Never load trained snapshots here."""
    start=now()
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(73)
        for key in sorted(set(j['inner'] for j in jobs)):
            if key=='cnn':
                m=controls.cnn(5).cuda().to(memory_format=torch.channels_last)
                forward=m
            else:
                m=factory(key).build(dict(width=64,inner=key),73).cuda().add_task('dummy',5,73)
                forward=lambda v:m(v,'dummy')
            opt=torch.optim.AdamW(m.parameters(),lr=.003,fused=True,capturable=True)
            x=torch.randn(64,3,32,32,device='cuda')
            y=torch.arange(64,device='cuda')%5
            for _ in range(4):
                opt.zero_grad(set_to_none=True)
                cross_entropy(forward(controls.augment(x,None).contiguous()),y).backward()
                opt.step()
            if key!='cnn':
                from model.loo import score as loo_score
                with torch.no_grad():
                    loo_score(m.eval().features(x,'dummy'),y,5)
    print('synthetic warmup',now()-start)

def validate(plan,jobs):
    phases=set(j['phase'] for j in jobs)
    assert len(phases)==1 and phases <= {'test','confirm','hold'}
    if 'test' in phases:
        lock=json.loads(Path('lock.json').read_bytes())
        assert lock['plans'][plan.name]==digest(plan)
        assert digest('test.json')==lock['test_sha']
        for key,h in lock['sources'].items():
            assert digest(key)==h,key
        assert all(j['task'] in protocol.orders()[0]+['c10all'] for j in jobs)
    else:
        assert all(j['task'] in ('c10','c11') for j in jobs)

if __name__=='__main__':
    plan=Path(sys.argv[1])
    environment(plan)
    training_stream=torch.cuda.Stream()
    jobs=json.loads(plan.read_bytes())['jobs']
    validate(plan,jobs)
    if jobs[0]['phase']!='hold':
        with torch.cuda.stream(training_stream):
            warmup(jobs)
        # Decode RGB archives once. Reading any query remains confined to score().
        images('c100')
        if any(j['task']=='c10all' for j in jobs): images('c10')
    for j in jobs:
        p=Path(j['name']+'.json')
        if p.exists():
            q=json.loads(p.read_bytes())
            assert all(q[k]==v for k,v in j.items())
            if j['parent']: assert q['parent_sha']==digest(j['parent']+'.pt')
            for ext in ('pt','npz'):
                assert digest(p.with_suffix('.'+ext))==q[ext+'_sha']
        else:
            with torch.cuda.stream(training_stream):
                if j['method']=='cnn':
                    from cnn import adapt_cnn
                    adapt_cnn(j)
                else:
                    adapt(j)

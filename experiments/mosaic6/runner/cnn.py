"""Scratch CNN with V topology, cosine AdamW and identical support schedule prefix."""
import math
from trainer import (torch, np, controls, protocol, subset, tasks, now, sha,
                     json, query, atomic_pt, Path, save, digest, cross_entropy)

def adapt_cnn(job):
    t,k,s=job['task'],job['k'],job['seed']
    assert job['mode']=='reset' and not job['parent'] and job['probe']==0
    start=now()
    torch.cuda.reset_peak_memory_stats()
    seed=protocol.adapt_seed(t,s)
    rows=protocol.ids(tasks,t,k,s)
    x,y,ids=subset(t,rows)
    torch.manual_seed(seed)
    m=controls.cnn(len(rows)).cuda().to(memory_format=torch.channels_last)
    head_sha=sha(b''.join(p.detach().cpu().numpy().tobytes() for p in m[-1].parameters()))
    opt=torch.optim.AdamW(m.parameters(),lr=.003,fused=True)
    steps=job['steps']
    batch=job['batch']
    batches=torch.Generator(device='cuda').manual_seed(seed)
    schedule=torch.cat([torch.randint(len(y),(n,batch),device='cuda',generator=batches)
                        for n in (120,steps[-1]-120)])
    aug=torch.empty((steps[-1],3,batch),device='cuda',dtype=torch.int32)
    rng=torch.Generator(device='cuda').manual_seed(seed+1234567)
    arrays=dict(support_id=ids)
    elapsed=0.
    times,curve,acc=[],[],[]
    for a,b in zip([0]+steps,steps):
        m.train()
        for i in range(a,b):
            opt.param_groups[0]['lr']=.0015*(1+math.cos(math.pi*i/steps[-1]))
            ix=schedule[i]
            z=controls.augment(x[ix],rng,aug[i])
            opt.zero_grad(set_to_none=True)
            cross_entropy(m(z),y[ix]).backward()
            opt.step()
        begin=now()
        times.append(begin-start-elapsed)
        q,labels,ii=query(t,job['phase'])
        with torch.no_grad():
            z=torch.cat([m.eval()(v) for v in q.split(256)])
            acc.append(100*(z.argmax(1)==labels).sum().item()/len(labels))
            curve.append(z.cpu().numpy())
        elapsed+=now()-begin
    arrays.update(ids=ii,labels=labels.cpu().numpy(),logits=np.stack(curve))
    assert np.isfinite(arrays['logits']).all()
    path=Path(job['name'])
    path.parent.mkdir(exist_ok=True,parents=True)
    pt=path.with_suffix('.pt')
    pt_sha=atomic_pt(pt,dict(model={k:v.cpu() for k,v in m.state_dict().items()},
                            task=t,k=k,seed=s,phase=job['phase']))
    assert pt.stat().st_size<=2**21
    tmp=path.with_suffix('.partial')
    out=path.with_suffix('.npz')
    with tmp.open('wb') as f:
        np.savez_compressed(f,**arrays)
    tmp.replace(out)
    record=dict(job,parent_sha='',pt_sha=pt_sha,npz_sha=digest(out),
                support_sha=sha(json.dumps(rows,separators=(',',':')).encode()),
                head_sha=head_sha,batch_sha=sha(schedule.cpu().numpy().tobytes()),
                aug_sha=sha(aug.cpu().numpy().tobytes()),times=times,accuracy=acc,
                batch120_sha=sha(schedule[:120].cpu().numpy().tobytes()),
                aug120_sha=sha(aug[:120].cpu().numpy().tobytes()),matrix={t:acc[-1]},
                bytes=pt.stat().st_size,seconds=now()-start,proposals=[],choice=-1,
                peak=torch.cuda.max_memory_allocated())
    save(path.with_suffix('.json'),record)
    print(path,acc,round(record['seconds'],3))

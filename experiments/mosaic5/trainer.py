"""Mosaic V. One plan per process. Commit a job by writing its JSON last."""
import hashlib, json, os, sys, time
from pathlib import Path
if __name__=='__main__' and json.loads(Path(sys.argv[1]).read_bytes()).get('deterministic'):
    os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import torch
import torch.nn.functional as F
import numpy as np
import data, controls
from queue_runner import save
from telemetry_check import A100, A10

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def tensor_sha(t):
    return hashlib.sha256(t.detach().contiguous().cpu().numpy().tobytes()).hexdigest()

def module_sha(m):
    hashes = [(k,tensor_sha(v)) for k,v in m.state_dict().items()]
    return hashlib.sha256(json.dumps(hashes).encode()).hexdigest()

def map_sha(m):
    return hashlib.sha256(json.dumps(m.hard_map(),sort_keys=True).encode()).hexdigest()

def take(bank,task,rows,split='train'):
    ids = [i for r in rows for i in r]
    y = [c for c,r in enumerate(rows) for _ in r]
    return (bank[task['dataset']][split][torch.tensor(ids,device='cuda')],
            torch.tensor(y,device='cuda'), np.array(ids))

def epochs(n,steps,batch,seed,device):
    if steps*batch<n:
        raise ValueError('training schedule shorter than support')
    gen=torch.Generator(device=device).manual_seed(seed)
    return torch.cat([torch.randperm(n,device=device,generator=gen)
                      for _ in range((steps*batch+n-1)//n)])[:steps*batch].reshape(steps,batch)

def run(job,bank,tasks,root):
    name = job['id']
    method = job['method']
    src = method=='source'
    if not src:
        task = tasks[job['task']]
        k, support = job['k'], job['support']
        seed = data.adapt_seed(job['task'],job['bank'],support)
        classes = len(task['classes'])
        rows = [r[:k] for r in task['support'][str(support)]] if k else task['fit']
        assert not k or all(len(r)==k for r in rows)
        x,y,sids = take(bank,task,rows)
        split = job['split']
        assert (task['split'],split) in [('validation','validation'),('validation','confirm'),('target','test')]
        xt,yt,ids = take(bank,task,task['hold' if split=='validation' else split],
                         'test' if split=='test' else 'train')
    else:
        seed = job['bank']
    torch.manual_seed(seed)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.time()
    log = {}
    if src:
        ckpt,log = source(job,bank,tasks)
    elif method in ('cnn','cnn_aug'):
        schedule=epochs(len(x),400,128,seed,x.device) if job.get('epochs') else None
        m = controls.train_cnn(x,y,classes,seed,aug=method=='cnn_aug',schedule=schedule)
        if schedule is not None:
            log.update(_schedule=schedule.cpu().numpy(),sampled_sha=tensor_sha(schedule),n_unique=len(x))
        ckpt = dict(state=m.state_dict(),classes=classes)
        infer = m
        log.update(steps=400, images=400*128)
    elif method.startswith('iv_'):
        import gpu_graph
        ckpt,infer,metadata = gpu_graph.adapt(dict(job,seed=job['bank'],mode='dag'),x,y,classes,seed)
        log = dict(iv=metadata,images=metadata['images'])
    elif method=='linear_q4':
        ckpt = dict(state=controls.q4(x,y,classes))
        infer = lambda z: controls.predict_q4(z,**ckpt['state'])
    else:
        ckpt,infer,log = adapt(job,x,y,classes,seed)
    torch.cuda.synchronize()
    log.update(fit_s=time.time()-start)
    if not src:
        infer_start = time.perf_counter()
        with torch.no_grad():
            scores = torch.cat([infer(z) for z in xt.split(512)]).float()
        torch.cuda.synchronize()
        log['inference_s'] = time.perf_counter()-infer_start
        assert torch.isfinite(scores).all()
        pred = scores.argmax(-1)
        correct = (pred==yt).sum().item()
        log.update(acc=correct/len(yt),correct=correct,n=len(yt),counts=list(map(len,rows)),
                   ce=F.cross_entropy(scores,yt).item(),logits_sha=tensor_sha(scores))
        extra = {}
        if job.get('window') or job.get('finish'):
            extra['route_history'] = log.pop('_history')
        if job.get('epochs'):
            scheduled = log.pop('_schedule')
            actual = np.asarray(sids,dtype='<i8')[scheduled]
            assert np.array_equal(np.sort(actual.ravel()[:len(sids)]),np.sort(sids))
            extra['sampled_id'] = actual
            log.update(sampled_id_sha=hashlib.sha256(actual.tobytes()).hexdigest(),
                       complete_passes=actual.size//len(sids))
        if job.get('record_soft'):
            with torch.no_grad():
                soft = torch.cat([infer(z,hard=False) for z in xt.split(512)]).float()
            log.update(soft_acc=(soft.argmax(-1)==yt).float().mean().item())
            extra['soft_logits'] = soft.cpu().numpy()
        tmp = root/(name+'.tmp.npz')
        np.savez_compressed(tmp,example_id=ids,support_id=sids,y=yt.cpu().numpy(),
                            pred=pred.cpu().numpy(),logits=scores.cpu().numpy(),**extra)
        tmp.replace(root/(name+'.npz'))
        log['npz_sha']=sha(root/(name+'.npz'))
    tmp = root/(name+'.tmp.pt')
    torch.save(ckpt,tmp)
    tmp.replace(root/(name+'.pt'))
    log.update(pt_sha=sha(root/(name+'.pt')),peak_bytes=torch.cuda.max_memory_allocated(),
               start=start,end=time.time(),seconds=time.time()-start)
    save(root/(name+'.json'),dict(job,**log))
    print(name,log.get('acc'),log['seconds'],log['peak_bytes'])

def main(plan):
    p = json.loads(plan.read_bytes())
    torch.use_deterministic_algorithms(bool(p.get('deterministic')))
    torch.backends.cudnn.deterministic=bool(p.get('deterministic'))
    assert sha('splits.json')==p['splits']
    for file,digest in p.get('expected_sha',{}).items():
        assert sha(file)==digest,file
    tasks = json.loads(Path('splits.json').read_bytes())['tasks']
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(2)
    if any(j.get('split')=='test' for j in p['jobs']):
        assert p.get('freeze_commit') and p.get('test_sha256')
    save(plan.with_suffix('.env.json'),dict(torch=str(torch.__version__),
         cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),
         device=torch.cuda.get_device_name(),cublas=os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
         deterministic=torch.are_deterministic_algorithms_enabled(),
         cudnn_deterministic=torch.backends.cudnn.deterministic,
         benchmark=torch.backends.cudnn.benchmark,
         tf32=[torch.backends.cudnn.allow_tf32,torch.backends.cuda.matmul.allow_tf32],
         files={f.name:sha(f) for f in Path('.').glob('*.py')}))
    if 'test_sha256' in p:
        assert p['freeze_commit'] and sha('test.json')==p['test_sha256']
        for name,rows in json.loads(Path('test.json').read_bytes()).items():
            tasks[name]['test']=rows
    bank = {key:{s:torch.as_tensor(v,device='cuda').float().sub_(127.5).div_(127.5)
                 for s,v in data.read(path,key)[0].items() if s=='train' or 'test_sha256' in p}
            for key,path in [('c100',A100),('c10',A10)]
            if key=='c100' or any(j.get('task')=='c10all' for j in p['jobs'])}
    root = Path(plan.stem)
    root.mkdir(exist_ok=True)
    print('loaded',time.time(),torch.cuda.mem_get_info())
    for j in p['jobs']:
        record = root/(j['id']+'.json')
        if record.exists():
            row = json.loads(record.read_bytes())
            assert all(row[k]==v for k,v in j.items())
            assert row['pt_sha']==sha(record.with_suffix('.pt'))
            if 'npz_sha' in row:
                assert row['npz_sha']==sha(record.with_suffix('.npz'))
            continue
        run(j,bank,tasks,root)


def pack(m,config):
    return dict(config=config,state=m.state_dict(),hard=m.hard_map())

def source(job,bank,tasks):
    from model import Mosaic
    config=dict(classes=5,width=job.get('width',64),tasks=10,skip=job.get('skip',False),unit=job.get('unit',False),spatial=job['spatial'],growth=job['growth'])
    if job.get('pyramid'):
        # Changing just the RGB convolution otherwise shifts the CPU draws for
        # every subsequent initializer, even at fixed width and bank seed.
        config['pyramid'] = True
        start_rng = torch.get_rng_state()
        m = Mosaic(**config)
        torch.set_rng_state(start_rng)
        anchor = Mosaic(**dict(config,pyramid=False))
        state = anchor.state_dict()
        state['bank.patch.0.weight'] = m.bank.patch[0].weight.detach().clone()
        m.load_state_dict(state)
        m.cuda()
    else:
        m = Mosaic(**config).cuda()
    m.routes.data.mul_(job.get('margin',1.))
    parts = [tasks[f'c{i:02d}'] for i in range(10)]
    fit = [take(bank,t,t['fit']) for t in parts]
    sizes = torch.tensor([len(a) for a,b,c in fit],device='cuda')[:,None]
    def stack(split):
        rows = [take(bank,t,t[split]) for t in parts]
        return [torch.stack(values) for values in list(zip(*rows))[:2]]
    xt,yt = stack('hold')
    x,y = [torch.cat(v) for v in list(zip(*fit))[:2]]
    offsets = sizes.cumsum(0)-sizes
    opt = torch.optim.AdamW(m.parameters(),lr=.003,fused=True)
    steps = job.get('stop_at',job['steps'])
    b = job.get('batch',32)
    hist = []
    growth = []
    sampled = torch.empty(steps,10,b,device='cuda',dtype=torch.long)
    aug_ids = torch.empty(steps,3,10*b,device='cuda',dtype=torch.uint8) if job.get('aug') else None
    head_sha = module_sha(m.head)
    first = 0
    if job.get('resume'):
        ck = torch.load(job['resume'],weights_only=True,map_location='cpu')
        assert ck['config']==config and ck['bank']==job['bank']
        m.set_map(ck['hard'])
        m.load_state_dict(ck['state'])
        opt.load_state_dict(ck['optimizer'])
        first = ck['step']
        hist,growth = ck['history'],ck['lineage']
        sampled[:first].copy_(ck['sampled'])
        if aug_ids is not None:
            aug_ids[:first].copy_(ck['aug'])
        torch.set_rng_state(ck['cpu'])
        torch.cuda.set_rng_state(ck['cuda'])
    for i in range(first,steps+1):
        if str(i) in job.get('save_steps',{}):
            path = Path(job['save_steps'][str(i)])
            tmp = path.with_suffix('.tmp')
            torch.save(dict(pack(m,config),bank=job['bank'],step=i,optimizer=opt.state_dict(),
                            cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(),
                            history=hist,lineage=growth,sampled=sampled[:i].clone(),
                            aug=aug_ids[:i].clone() if aug_ids is not None else None),tmp)
            tmp.replace(path)
        if i==steps:
            break
        if i in job.get('grow',[]):
            from growth import grow
            rng = tensor_sha(torch.cuda.get_rng_state())
            before = [module_sha(m),map_sha(m)]
            torch.cuda.synchronize()
            began = time.perf_counter()
            factory = dict(job.get('factory',{}))
            if len(growth)==1 and job.get('guide'):
                guide_rows = [take(bank,t,[r[:16] for r in t['fit']]) for t in parts]
                guide = tuple(torch.stack(v) for v in list(zip(*guide_rows))[:2])
                assert guide[1].shape==(10,80)
                factory['guide'] = guide
            growth.append(grow(m,xt,yt,generation=len(growth)+1,**factory))
            torch.cuda.synchronize()
            growth[-1]['seconds'] = time.perf_counter()-began
            growth[-1]['cuda_rng'] = [rng,tensor_sha(torch.cuda.get_rng_state())]
            growth[-1]['before_sha'] = before
            growth[-1]['after_sha'] = [module_sha(m),map_sha(m)]
            m.train()
        ids = (torch.rand(10,b,device='cuda')*sizes).long()+offsets
        sampled[i].copy_(ids)
        xb = x[ids]
        if job.get('aug'):
            xb = controls.augment(xb.flatten(0,1),None,aug_ids[i]).reshape_as(xb)
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(m(xb,hard=job.get('hard',True)).flatten(0,1),y[ids].flatten())
        loss.backward()
        opt.step()
        if (i+1)%100==0 or i+1==steps:
            m.eval()
            with torch.no_grad():
                val = torch.cat([m(z) for z in xt.split(64,dim=1)],dim=1)
                pred = val.argmax(-1)
                hist.append(dict(step=i+1,train_loss=loss.item(),
                                 hold_ce=F.cross_entropy(val.flatten(0,1),yt.flatten()).item(),
                                 hold=(pred==yt).float().mean(1).tolist(),time=time.time()))
            print(hist[-1])
            m.train()
    return pack(m,config),dict(history=hist,lineage=growth,images=steps*10*b,first_step=first,
                               new_images=(steps-first)*10*b,sampled_sha=tensor_sha(sampled),
                               aug_sha=tensor_sha(aug_ids) if aug_ids is not None else None,
                               head_sha=head_sha,final_sha=module_sha(m),map_sha=map_sha(m))

def adapt(job,x,y,classes,seed):
    from model import Mosaic
    d = torch.load(job['source'],weights_only=True,map_location='cpu')
    m = Mosaic(**d['config']).set_map(d['hard'])
    m.load_state_dict(d['state'])
    torch.manual_seed(seed)
    m = m.cuda().transfer(classes)
    head_sha = tensor_sha(torch.cat([p.flatten() for p in m.head.parameters()]))
    config = dict(d['config'],classes=classes,tasks=1)
    if job.get("drop"):
        from growth import drop_growth
        m = drop_growth(m)
    base = m.hard_map()
    if job.get('neighborhood'):
        import model_search as ms
        mode = job['neighborhood']
        if mode in ('near','random'):
            m = ms.restrict(m,mode=mode,seed=seed,k=4)
        if job.get('probe'):
            m = ms.probe(m,job['bank'])
    if job.get('moments'):
        from trainer_moments import measure
        initial_moments = measure(m.eval(),x,y)['moments']
        m.train()
    control = job.get('control')
    if control:
        import model_controls as ctrl
    if control=='randomize':
        m = ctrl.randomize(m,x,y,seed,0)
    if control=='discrete':
        initial = {k:v.clone() for k,v in m.state_dict().items() if k!='routes'}
        schedule=epochs(len(x),job['steps'],128,seed,x.device) if job.get('epochs') else None
        m = ctrl.discrete(m,x,y,seed,job['steps'],schedule=schedule)
        assert all(torch.equal(v,m.state_dict()[k]) for k,v in initial.items())
        assert torch.all((m.routes==0)|(m.routes==1))
        change = (torch.tensor(base['ids'])!=torch.tensor(m.hard_map()['ids'])).float()
        log=dict(changed=change.mean().item(),immutable=True,head_sha=head_sha,images=job['steps']*128)
        if schedule is not None:
            log.update(_schedule=schedule.cpu().numpy(),sampled_sha=tensor_sha(schedule),n_unique=len(x))
        return dict(pack(m,config),base=base),m.eval(),log
    if job.get("fixed"):
        m.routes.requires_grad_(False)
    old = m.routes.detach().argmax(-1)
    opt = torch.optim.AdamW([dict(params=[m.routes],lr=.04),dict(params=m.head.parameters(),lr=.01)],fused=True)
    steps = job['steps']
    b = job.get('batch',128)
    sampled = torch.empty(steps,b,device='cuda',dtype=torch.long)
    aug_ids = torch.empty(steps,3,b,device='cuda',dtype=torch.uint8) if job.get('aug') else None
    first = 0
    if job.get('finish'):
        from model_window import RouteWindow
        assert steps in (160,512) and not job.get('capture') and not job.get('window')
        w=RouteWindow(m,mode=job['finish'],start=steps//2+1,stop=3*steps//4)
    if job.get('window'):
        from model_window import RouteWindow
        mode = job['window']
        assert steps==160 and aug_ids is not None and not job.get('capture')
        w = RouteWindow(m,mode=mode,start=81,stop=160 if mode=='observe' else 120)
        checkpoint = Path(job['window_state'])
        if mode!='observe':
            shared = torch.load(checkpoint,map_location='cpu',weights_only=True)
            assert shared['source']==job['source'] and shared['seed']==seed
            first=120
            m.head.load_state_dict(shared['head'])
            m.routes.data.copy_(shared['routes'])
            opt.load_state_dict(shared['optimizer'])
            sampled[:first].copy_(shared['sampled'])
            aug_ids[:first].copy_(shared['aug'])
            w.history[:39].copy_(shared['history'][:39])
            w.recorded=39
            w.after(m,120)
            assert torch.equal(w.history.cpu(),shared['history'])
            torch.set_rng_state(shared['cpu'])
            torch.cuda.set_rng_state(shared['cuda'])
    if job.get('capture'):
        from trainer_capture import updates
        assert not job.get('layers') and job.get('hard',True)
        loss = updates(m,x,y,steps,b,sampled,aug_ids)
    else:
        if job.get('epochs'):
            schedule = epochs(len(x),steps,b,seed,x.device)
        for i in range(first,steps):
            ix = schedule[i] if job.get('epochs') else torch.randint(len(x),(b,),device='cuda')
            sampled[i].copy_(ix)
            z = controls.augment(x[ix],None,aug_ids[i]) if job.get('aug') else x[ix]
            if job.get('contiguous'):
                z = z.contiguous()
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(m(z,hard=job.get('hard',True)),y[ix])
            loss.backward()
            if job.get('layers'):
                g = m.routes.grad
                assert g.ndim==4 and len(g)==6
                if job['layers']=='early':
                    g[3:].zero_()
                else:
                    g[:3].zero_()
            opt.step()
            if job.get('finish'):
                w.after(m,i+1)
            if job.get('window'):
                w.after(m,i+1)
                if mode=='observe' and i==119:
                    tmp=checkpoint.with_suffix('.tmp')
                    torch.save(dict(source=job['source'],seed=seed,routes=m.routes.detach(),
                                    head=m.head.state_dict(),optimizer=opt.state_dict(),
                                    history=w.history[:40].clone(),sampled=sampled[:120].clone(),
                                    aug=aug_ids[:120].clone(),cpu=torch.get_rng_state(),
                                    cuda=torch.cuda.get_rng_state()),tmp)
                    tmp.replace(checkpoint)
    if control in ('free','scratch'):
        m = ctrl.free(m,x,y,seed,steps,scratch=control=='scratch')
        opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=.003,fused=True)
        for i in range(job.get('extra',steps)):
            ix = torch.randint(len(x),(b,),device='cuda')
            z = controls.augment(x[ix],None) if job.get('aug') else x[ix]
            if job.get('contiguous'):
                z = z.contiguous()
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(m(z),y[ix])
            loss.backward()
            opt.step()
    m.eval()
    log = dict(train_loss=loss.item(),images=(steps+job.get('extra',0))*b,changed=(old!=m.routes.argmax(-1)).float().mean().item())
    log['level_change'] = (old!=m.routes.argmax(-1)).float().mean((-1,-2)).tolist()
    log.update(head_sha=head_sha,sampled_sha=tensor_sha(sampled))
    log.update(map_sha=map_sha(m),aug_sha=tensor_sha(aug_ids) if aug_ids is not None else None)
    if job.get('window'):
        log.update(window=w.report(m),window_sha=sha(checkpoint),first_step=first,new_images=(steps-first)*b,
                   _history=w.history.cpu().numpy().astype(np.uint8))
    if job.get('finish'):
        log.update(window=w.report(m),_history=w.history.cpu().numpy().astype(np.uint8))
    if job.get('neighborhood'):
        log['search'] = ms.stats(m,base)
    if job.get('moments'):
        log['initial_moments'] = initial_moments
        log['support_eval'] = measure(m,x,y)
    if job.get('epochs'):
        log['_schedule'] = sampled.cpu().numpy()
        log['n_unique'] = len(np.unique(log['_schedule']))
        assert log['n_unique']==len(x)
    with torch.no_grad():
        if len(x)>512:
            probe = torch.cat([(y==i).nonzero().flatten()[:512//classes] for i in range(classes)])
            px,py = x[probe],y[probe]
        else:
            px,py = x,y
        log['train_probe_counts'] = np.bincount(py.cpu().numpy(),minlength=classes).tolist()
        log['train_acc'] = (m(px).argmax(1)==py).float().mean().item()
    return dict(pack(m,config),base=base),m,log

if __name__=='__main__':
    main(Path(sys.argv[1]))


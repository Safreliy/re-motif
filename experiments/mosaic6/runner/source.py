"""Source pretraining on ten simultaneous tasks. Flat deployment alongside V modules."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import time, json, sys, hashlib, shutil
from pathlib import Path
import numpy as np
import torch
from torch.nn.functional import cross_entropy
import protocol, model, data, controls
from queue_runner import save

torch.use_deterministic_algorithms(True)
torch.backends.cudnn.deterministic=True
torch.backends.cudnn.allow_tf32=False
torch.backends.cuda.matmul.allow_tf32=False
torch.set_num_threads(2)
tasks=protocol.load_tasks('splits.json')
files={'c100':'../mosaic3-02c9c8d7/data/cifar-100-binary.tar.gz','c10':'../mosaic4-958a5278/cifar-10-binary.tar.gz'}
def sha(b):
    return hashlib.sha256(b).hexdigest()
def digest(path):
    return sha(Path(path).read_bytes())
def now():
    torch.cuda.synchronize()
    return time.perf_counter()
def atomic_pt(path,payload):
    temp=Path(str(path)+'.partial')
    with temp.open('wb') as f:
        torch.save(payload,f)
    temp.replace(path)
    return digest(path)
def environment(plan):
    keys=[*Path('.').glob('*.py'),*Path('model').glob('*.py'),*Path('protocol').glob('*.py')]
    save(plan.with_suffix('.env.json'),dict(torch=str(torch.__version__),cuda=torch.version.cuda,
        cudnn=torch.backends.cudnn.version(),free=shutil.disk_usage('.').free,
        sources={k.as_posix():digest(k) for k in keys},plan=digest(plan)))
def pixels():
    return data.read(files['c100'],'c100')[0]['train']
def factory(inner):
    if inner in ('plain','deep'):
        import plain
        return plain
    return model

def train(job,rgb):
    start=now()
    seed=job['seed']
    batch=job['batch']
    steps=job['steps']
    groups=[tasks[f'c{i:02}']['fit'] for i in range(10)]
    ids=sum((sum(rows,[]) for rows in groups),[])
    labels=sum(([5*i+j for j,row in enumerate(rows) for _ in row] for i,rows in enumerate(groups)),[])
    x=torch.tensor(rgb[ids],device='cuda').float()/127.5-1
    y=torch.tensor(labels,device='cuda')
    m=factory(job["config"]["inner"]).build(job['config'],seed).cuda().add_task('source',50,seed+313)
    opt=torch.optim.AdamW(m.parameters(),lr=job.get('lr',.003),fused=True,capturable=True)
    torch.manual_seed(seed+700)
    ix=torch.randint(len(y),(batch,),device='cuda')
    ar=torch.arange(batch,device='cuda')
    def step():
        ix.random_(len(y))
        z=controls.augment(x[ix],None).contiguous()
        opt.zero_grad(set_to_none=True)
        logits=m(z,'source').view(-1,10,5)[ar,y[ix]//5]
        loss=cross_entropy(logits,y[ix]%5)
        loss.backward()
        opt.step()
        return loss
    losses=[]
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(8): loss=step()
        g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(g,stream=stream):
            loss=step()
        for i in range(8,steps):
            g.replay()
            if (i+1)%200==0 or i==steps-1:
                losses.append(loss.item())
                print(job['name'],i+1,losses[-1],now()-start)
    fit=now()-start
    path=Path(job['name']+'.pt')
    path.parent.mkdir(parents=True,exist_ok=True)
    assert np.isfinite(losses).all()
    h=atomic_pt(path,dict(model=m.export(),seed=seed))
    record=dict(job,loss=losses,pt_sha=h,fit_s=fit,bytes=path.stat().st_size,
                seconds=now()-start,peak=torch.cuda.max_memory_allocated())
    save(path.with_suffix('.json'),record)

if __name__=='__main__':
    plan=Path(sys.argv[1])
    environment(plan)
    rgb=pixels()
    for j in json.loads(plan.read_bytes())['jobs']:
        p=Path(j['name']+'.json')
        if p.exists():
            q=json.loads(p.read_bytes())
            assert all(q[k]==v for k,v in j.items()) and q['pt_sha']==digest(p.with_suffix('.pt'))
        else:
            train(j,rgb)

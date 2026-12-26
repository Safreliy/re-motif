"""S1G. Planted overlap threshold for a shared FFN repair in a 3:8 bottleneck."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import hashlib
from pathlib import Path
import sys
import time
import json
import torch
import numpy as np

CPU='--check-cpu' in sys.argv
OUT=Path('gpu-smoke.json') if CPU else Path('/kaggle/working/s1g.json')
N,M,K=192,512,9
PRIVATE=16*(N+M)
SHARED=K*(N+2*M)
assert SHARED<PRIVATE
def fit(seed,rho):
    rng=np.random.default_rng(seed)
    active=np.arange(N)%64>=2
    right=np.zeros((N,K*2))
    right[active]=np.linalg.qr(rng.normal(size=(active.sum(),2*K)))[0]
    bases=(right[:,:K],rho*right[:,:K]+np.sqrt(1-rho*rho)*right[:,K:])
    err=np.stack([np.linalg.qr(rng.normal(size=(M,K)))[0]@b.T for b in bases])
    noise=rng.normal(size=err.shape)*active
    err+=0.18*noise*np.linalg.norm(err)/np.linalg.norm(noise)
    err*=0.47/np.max(np.abs(err))
    codes=rng.integers(1,15,err.shape)
    codes[:,:,::64]=0
    codes[:,:,1::64]=15
    w=codes+err
    g=w.reshape(-1,64)
    lo=g.min(1,keepdims=True)
    scale=(g.max(1,keepdims=True)-lo)/15
    q=(np.rint((g-lo)/scale)*scale+lo).reshape(err.shape)
    assert np.array_equal(q,codes)
    e=w-q
    lam,vec=np.linalg.eigh(e.transpose(0,2,1)@e)
    ranks=np.bincount(np.argsort(lam.ravel())[-16:]//N,minlength=2)
    assert ranks.sum()==16
    v=np.linalg.eigh(e.reshape(-1,N).T@e.reshape(-1,N))[1][:,-K:]
    def factors(a,b):
        return [(a@b).astype('f2').astype('f'),b.astype('f2').astype('f')]
    private=[factors(a,b[:,-r:] if r else b[:,:0]) for a,b,r in zip(e,vec,ranks)]
    left,base=factors(e,v)
    assert sum(a.size+b.size for a,b in private)==PRIVATE and left.size+base.size==SHARED
    def gain(m):return float(1-np.sum((e-m)**2)/np.sum(e**2))
    pop=[gain(np.stack([a@b.T for a,b in private])),gain(left@base.T)]
    return e,private,left,base,ranks.tolist(),pop,rng

def measure(seed,rho,device):
    e,private,a,b,ranks,expected,rng=fit(seed,rho)
    def t(x):return torch.tensor(x,dtype=torch.float32,device=device)
    e,a,b=map(t,(e,a,b))
    x=t(rng.normal(size=(512,N)))
    y=t(rng.normal(size=(1536,N)))
    target=y@e.mT
    with torch.no_grad():
        ref=torch.stack([(y@t(v))@t(u).T for u,v in private])
        shared_features=y@b
        joint=shared_features@a.mT
        def gain(z):return 1-((z-target)**2).sum()/(target**2).sum()
        scores=[float(gain(z)) for z in (ref,joint)]
        assert np.max(np.abs(np.subtract(scores,expected)))<0.05
    if joint.device.type!=device: raise RuntimeError('unexpected device')
    start=b+t(rng.normal(size=b.shape))*0.25/np.sqrt(N)
    start.requires_grad_(True)
    loss=(((x@start)@a.mT-x@e.mT)**2).mean((1,2))
    grads=torch.stack([torch.autograd.grad(loss[i],start,retain_graph=i==0)[0] for i in range(2)])
    with torch.no_grad():
        step=0.01*start.norm()*grads/grads.norm(dim=(1,2),keepdim=True).clamp_min(1e-12)
        def held(h):return (((y@h)@a.mT-target)**2).mean((1,2))
        initial=held(start)
        change=torch.stack([(initial-held(start-d))/initial for d in step])
        cosine=(grads[0]*grads[1]).sum()/(grads[0].norm()*grads[1].norm())
    return dict(seed=seed,rho=rho,ranks=ranks,population=expected,scores=scores,transfer=change.tolist(),cosine=float(cosine))

def main():
    tic=time.monotonic()
    device='cpu' if CPU else 'cuda'
    if not CPU and not torch.cuda.is_available():raise RuntimeError('CUDA hardware absent')
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    info=dict(backend=device,device_kind='cpu' if CPU else torch.cuda.get_device_name(0),
              torch=str(torch.__version__),numpy=np.__version__,n=N,m=M,shared_rank=K,
              mac_per_example=[PRIVATE,SHARED],fp16_factor_bytes=[PRIVATE*2,SHARED*2],
              metric='fraction corrected synthetic E squared output norm on Gaussian inputs. private allocated vs common. headers excluded',
              sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest() if '__file__' in globals() and Path(__file__).is_file() else None,
              rows=[])
    print(info,flush=True)
    for rho in ([0.,0.75,1.] if CPU else [0.,0.25,0.5,0.625,0.7,0.75,0.775,0.8,0.825,0.875,0.95,1.]):
        batch=[measure(s,rho,device) for s in range(801,803 if CPU else 817)]
        info['rows'].extend(batch)
        print(rho,np.mean([z['scores'] for z in batch],axis=0),flush=True)
    assert info['rows'][0]['scores'][0]>info['rows'][0]['scores'][1]
    assert info['rows'][-1]['scores'][0]<info['rows'][-1]['scores'][1]
    if not CPU: torch.cuda.synchronize()
    info.update(complete=True,elapsed_s=time.monotonic()-tic)
    OUT.write_text(json.dumps(info,allow_nan=False),encoding='utf8')

if __name__=='__main__': main()

"""Measure the largest transfer shapes on repeated source-fit pixels, without query labels."""
import json,os,sys,time
from pathlib import Path
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import numpy as np
import torch
from trainer import sha,save,data,A100,adapt,take,epochs,controls,tensor_sha

def main(plan):
    spec=json.loads(plan.read_bytes())
    assert sha('splits.json')==spec['splits']
    tasks=json.loads(Path('splits.json').read_bytes())['tasks']
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.set_num_threads(2)
    bank={'c100':{'train':torch.as_tensor(data.read(A100,'c100')[0]['train'],device='cuda').float().sub_(127.5).div_(127.5)}}
    fit=tasks['c00']['fit']+tasks['c01']['fit']
    rows=[(r*13)[:5000-int(i==5)] for i,r in enumerate(fit)]
    x,y,_=take(bank,tasks['c00'],rows)
    n=len(x)
    assert n==49999
    root=Path(plan.stem)
    root.mkdir(exist_ok=True)
    seed=20
    order_ref=None
    for job in spec['jobs']:
        tag=job['id']
        torch.manual_seed(seed)
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        start=time.perf_counter()
        log=dict(repeated_source_rows=n,query_shape=10000)
        method=job['method']
        if method.startswith('cnn'):
            sample=epochs(n,400,128,seed,'cuda')
            m=controls.train_cnn(x,y,10,seed,aug=method=='cnn_aug',schedule=sample)
            schedule=sample.cpu().numpy()
        elif method.startswith('iv_'):
            import gpu_graph
            _,m,_=gpu_graph.adapt(dict(method=method,source=job['source'],mode='dag',seed=0),x,y,10,seed)
            schedule=np.arange(n)
        elif method=='linear_q4':
            state=controls.q4(x,y,10)
            m=lambda z:controls.predict_q4(z,**state)
            schedule=np.arange(n)
        else:
            _,m,meta=adapt(job,x,y,10,seed)
            schedule=meta['_schedule']
        torch.cuda.synchronize()
        fit_s=time.perf_counter()-start
        with torch.no_grad():
            scores=torch.cat([m(z) for z in x[:10000].split(512)])
        torch.cuda.synchronize()
        total=time.perf_counter()-start
        assert scores.shape==(10000,10) and torch.isfinite(scores).all()
        assert np.array_equal(np.sort(schedule.ravel()[:n]),np.arange(n))
        if schedule.ndim==2:
            if order_ref is None:
                assert schedule.size==512*128
                order_ref=schedule.copy()
                np.savez_compressed(root/'sampled_positions.npz',indices=order_ref)
            assert np.array_equal(order_ref.ravel()[:schedule.size],schedule.ravel())
        log.update(positions=int(np.unique(schedule).size),passes=int(schedule.size//n),
                   order_sha=tensor_sha(torch.as_tensor(schedule)),peak_bytes=torch.cuda.max_memory_allocated(),
                   fit_s=fit_s,infer_s=total-fit_s,total_s=total)
        print(tag,log)
        save(root/(tag+'.json'),log)
        del m,scores

if __name__=='__main__':
    main(Path(sys.argv[1]))

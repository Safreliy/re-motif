"""Synthetic workload size only, repeats CIFAR-100 source train, never evaluates accuracy."""
import time
import torch
import gpu_graph
import controls


def profile(bank,manifest,take):
    task=manifest['c00']
    assert task['split']=='source' and manifest['c01']['split']=='source'
    rows=task['fit']+manifest['c01']['fit']
    x,y=take(bank,task,[(r*12)[:5000-(i==0)] for i,r in enumerate(rows)])
    assert len(x)==49999
    xt=x[::5]
    assert len(xt)==10000
    records=[]
    for method,mode,source in [('linear_q4',None,None),('cnn',None,None),
                               ('free_static','free','b01/00000.pt'),('free_grow','free','b01/00001.pt'),
                               ('free_static','spatial','f01/00000.pt'),('free_grow','spatial','f01/00001.pt'),
                               ('free_static','mesh','g01/00000.pt'),('free_grow','mesh','g01/00001.pt')]:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t=time.perf_counter()
        if method=='linear_q4':
            state=controls.q4(x,y,10)
            infer=lambda b: controls.predict_q4(b,**state)
        elif method=='cnn':
            infer=controls.train_cnn(x,y,10,20)
        else:
            job=dict(method=method,seed=0,source=source,mode=mode)
            _,infer,log=gpu_graph.adapt(job,x,y,10,20)
        torch.cuda.synchronize()
        fit=time.perf_counter()-t
        with torch.no_grad():
            logits=torch.cat([infer(b) for b in xt.split(512)])
        torch.cuda.synchronize()
        elapsed=time.perf_counter()-t
        assert logits.shape==(10000,10) and torch.isfinite(logits).all()
        row=dict(method=method,mode=mode,fit_s=fit,eval_s=elapsed-fit,total_s=elapsed,
                 simulated=True,source='c00+c01 FIT repeated',n=49999,n_eval=10000,
                 peak_bytes=torch.cuda.max_memory_allocated(),reserved_bytes=torch.cuda.max_memory_reserved())
        records.append(row)
        print(row)
        del infer,logits
    return records

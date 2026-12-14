"""Source-only fitting, adaptation, and hard-map inference."""
from pathlib import Path
import time
import torch
import library
import graph
import search


def train(job, bank, manifest, take):
    tasks = [(*take(bank,t,t['fit']),*take(bank,t,t['hold']))
             for t in manifest.values() if t['split']=='source']
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.time()
    t0 = time.perf_counter()
    lib,w,log = search.fit_source(tasks,job['seed'],'cuda',**job['config'])
    torch.cuda.synchronize()
    elapsed = time.perf_counter()-t0
    return (dict(job,start=start,end=time.time(),seconds=elapsed,log=log,
                 peak_bytes=torch.cuda.max_memory_allocated()),
            dict(lib=lib,w=w.detach().cpu()))


def adapt(job,x,y,classes,seed):
    method = job['method']
    if 'source' in job:
        ck = torch.load(Path(job['source']),map_location='cpu',weights_only=True)
        lib,w = ck['lib'],ck['w']
    else:
        lib,w = library.base(job['seed'])
    if method in ('random','damage'):
        random_lib,random_w = library.randomize(lib,w,job['seed'])
        if method=='random':
            lib,w = random_lib,random_w
    w = w.cuda()
    mode = 'fixed' if method.startswith('fixed') else 'iii' if method=='iii' else 'free'
    mode = job.get('mode',mode)
    discrete = method.startswith('discrete')
    config = job.get('adapt',{})
    start = time.perf_counter()
    g,h,log = search.adapt(lib,w,x,y,classes,seed,mode=mode,discrete=discrete,**config)
    torch.cuda.synchronize()
    elapsed = time.perf_counter()-start
    candidates = config.get('candidates',32)
    log.update(images=(candidates+int(not discrete))*len(x),
               search_s=elapsed,candidates_h=3600*candidates/elapsed)
    if method=='damage':
        lib,w = random_lib,random_w.cuda()
    if method=='free_weights':
        lib,w,g,h,extra = search.free_weights(lib,w,g,x,y,classes,seed)
        log['extra']=extra
    p = graph.Program(lib,[g]).to(x.device)
    def infer(batch):
        return graph.predict(p(batch,w)[0],h)
    return dict(lib=lib,w=w.detach().cpu(),map=g,head=h.detach().cpu()),infer,log

"""Run an ordered plan from the GPU working directory."""
import hashlib
import json
import sys
import time
from pathlib import Path

import torch
import data
import controls
from gpu_check import A100, A10
from runner import save


def take(bank, task, rows, split='train'):
    ix = torch.tensor([i for r in rows for i in r],device='cuda',dtype=torch.long)
    x = bank[task['dataset']][split][ix.flatten()]
    y = torch.tensor([c for c,r in enumerate(rows) for _ in r],device='cuda')
    return x,y


def run(job,bank,manifest):
    import gpu_graph
    if job['method']=='source':
        return gpu_graph.train(job,bank,manifest,take)
    task = manifest[job['task']]
    classes = len(task['classes'])
    method = job['method']
    support = job['support']
    seed = data.adapt_seed(job['task'],job['seed'],support)
    k = job['k']
    if k==0:
        assert job['task']=='c10all'
        rows=task['fit']
    else:
        rows = [r[:k] for r in task['support'][str(support)]]
        assert all(len(r)==k for r in rows)
    x,y = take(bank,task,rows)
    if task['split']=='target':
        xt,yt = take(bank,task,task['test'],'test')
        split = 'test'
    else:
        assert task['split'] in ('source','validation')
        xt,yt = take(bank,task,task['hold'])
        split = task['split']
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.time()
    tick = time.perf_counter()
    log = {}
    ckpt = None
    if method.startswith('cnn'):
        model = controls.train_cnn(x,y,classes,seed,aug=method=='cnn_aug')
        state = model.state_dict()
        infer = model
        log.update(images=400*128,steps=400)
    elif method=='linear_q4':
        state = controls.q4(x,y,classes)
        infer = lambda batch: controls.predict_q4(batch,**state)
        log.update(images=len(x))
    elif method=='head_only':
        import search,graph
        state = dict(head=search.ridge(controls.flat_features(x),y,classes))
        infer = lambda batch: graph.predict(controls.flat_features(batch),state['head'])
        log.update(images=len(x))
    else:
        ckpt,infer,log = gpu_graph.adapt(job,x,y,classes,seed)
    torch.cuda.synchronize()
    fit = time.perf_counter()-tick
    with torch.no_grad():
        pred = torch.cat([infer(batch).argmax(1) for batch in xt.split(512)])
    correct = (pred==yt).sum().item()
    end = time.time()
    log.update(counts=list(map(len,rows)),peak_bytes=torch.cuda.max_memory_allocated(), fit_s=fit,
               images_s=log['images']/fit)
    if ckpt is None:
        ckpt = dict(state_dict={key:v.detach().cpu() for key,v in state.items()},
                method=method, classes=classes)
    return dict(job,split=split,correct=correct,n=len(yt),seconds=time.perf_counter()-tick,
                start=start,end=end,pred=pred.tolist(),log=log), ckpt


def main(plan):
    jobs = json.loads(plan.read_bytes())
    meta = Path('manifest.json').read_bytes()
    digest = hashlib.sha256(meta).hexdigest()
    assert digest==jobs['manifest']
    manifest = json.loads(meta)['tasks']
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(2)
    if 'test_sha256' in jobs:
        assert jobs.get('freeze_commit')
        test = Path('test.json').read_bytes()
        assert hashlib.sha256(test).hexdigest()==jobs['test_sha256']
        for name,rows in json.loads(test).items():
            manifest[name]['test']=rows
    bank = {key:{s:torch.as_tensor(v,device='cuda').float().sub_(127.5).div_(127.5)
                 for s,v in sets.items() if s=='train' or 'test_sha256' in jobs}
            for key,sets in data.load(A100,A10).items()}
    print('loaded', digest, time.time(), torch.cuda.mem_get_info())
    root = Path(plan.stem)
    root.mkdir(exist_ok=True)
    if jobs.get('profile'):
        import gpu_profile
        x,_ = take(bank,manifest['c00'],[r[:128] for r in manifest['c00']['fit']])
        save(root/'profile.json',gpu_profile.benchmark(x))
    if jobs.get('numeric'):
        import gpu_profile
        save(root/'numeric.json',gpu_profile.adaptation(bank,manifest,take))
    if jobs.get('prefix'):
        import gpu_diagnostics
        save(root/'prefix.json',gpu_diagnostics.prefix(bank,manifest,take,jobs['prefix']))
    if jobs.get('latency'):
        import gpu_diagnostics
        save(root/'latency.json',gpu_diagnostics.latency(bank,manifest,take))
    if jobs.get('capture'):
        import gpu_capture
        save(root/'capture.json',gpu_capture.profile(bank,manifest,take))
    if jobs.get('simulate'):
        import gpu_full
        save(root/'simulation.json',gpu_full.profile(bank,manifest,take))
    if jobs.get('map_capture'):
        import gpu_capture
        save(root/'maps.json',gpu_capture.compare_maps(bank,manifest,take))
    for i,job in enumerate(jobs['jobs']):
        dest = root/f'{i:05d}.json'
        ckpt = dest.with_suffix('.pt')
        if dest.exists():
            prev = json.loads(dest.read_bytes())
            assert all(prev[key]==value for key,value in job.items())
            assert hashlib.sha256(ckpt.read_bytes()).hexdigest()==prev['sha256']
            continue
        result, model = run(job,bank,manifest)
        tmp = ckpt.with_suffix('.tmp')
        torch.save(model,tmp)
        tmp.replace(ckpt)
        result.update(checkpoint=ckpt.as_posix(),sha256=hashlib.sha256(ckpt.read_bytes()).hexdigest())
        save(dest,result)
        print(i+1,len(jobs['jobs']),job,result['seconds'],result.get('correct'),result.get('n'),time.time())


if __name__=='__main__':
    main(Path(sys.argv[1]))

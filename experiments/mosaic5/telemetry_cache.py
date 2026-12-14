"""Inference-only microbenchmark on source-fit data, using no labels."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time
import torch
import data
from model import Mosaic
from queue_runner import save
from telemetry_check import A100


def sha(f):
    return hashlib.sha256(Path(f).read_bytes()).hexdigest()


@torch.inference_mode()
def profile(model,x,warmup=10,repeats=3,count=50):
    """Synchronize each request. Inputs, outputs and prebuilt cache stay on device."""
    model.eval()
    device=x.device
    def sync():
        torch.cuda.synchronize(device)
    def timed(n):
        sync()
        samples=[]
        for _ in range(n):
            t0=time.perf_counter()
            out=model(x)
            sync()
            samples.append((time.perf_counter()-t0)*1e6)
        return out,samples
    ref,_=timed(warmup)
    build=model.kernels
    sync()
    before_cache_bytes=torch.cuda.memory_allocated(device)
    start=time.perf_counter()
    cache=build(True)
    sync()
    build_us=(time.perf_counter()-start)*1e6
    after_cache_bytes=torch.cuda.memory_allocated(device)
    tensors=cache if isinstance(cache,tuple) else (cache,)
    stored=sum(p.numel()*p.element_size() for p in tensors)
    def reuse(hard):
        assert hard
        return cache
    model.kernels=reuse
    result,_=timed(warmup)
    max_delta=float((ref-result).abs().max())
    changed=int((ref.argmax(1)!=result.argmax(1)).sum())
    exact=torch.equal(ref,result)
    online=[]
    cached=[]
    runs=[]
    for rep in range(repeats):
        for mode in (['online','cached'] if rep%2==0 else ['cached','online']):
            model.kernels=build if mode=='online' else reuse
            torch.cuda.reset_peak_memory_stats(device)
            base=torch.cuda.memory_allocated(device)
            output,samples=timed(count)
            micros=statistics.median(samples)
            peak=torch.cuda.max_memory_allocated(device)
            exact=exact and torch.equal(output,ref)
            max_delta=max(max_delta,float((output-ref).abs().max()))
            changed=max(changed,int((ref.argmax(1)!=output.argmax(1)).sum()))
            (online if mode=='online' else cached).append(micros)
            runs.append(dict(mode=mode,rep=rep,us=micros,raw_us=samples,base_bytes=base,peak_bytes=peak,allocated_delta=peak-base))
            del output
    del model.kernels
    return dict(n=len(x),warmup=warmup,repeats=repeats,count=count,build_us=build_us,
                before_cache_bytes=before_cache_bytes,after_cache_bytes=after_cache_bytes,
                storage_bytes=stored,runs=runs,online_us=statistics.median(online),
                cached_us=statistics.median(cached),exact=exact,max_abs=max_delta,changed=changed,
                fraction_saved=(statistics.median(online)-statistics.median(cached))/statistics.median(online))


def main(file):
    spec=json.loads(file.read_bytes())
    assert spec['deterministic'] and not spec['jobs']
    assert sha('splits.json')==spec['splits']
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    torch.use_deterministic_algorithms(True)
    tasks=json.loads(Path('splits.json').read_bytes())['tasks']
    ids=[i for group in tasks['c00']['fit'] for i in group][:512]
    pixels=torch.as_tensor(data.read(A100,'c100')[0]['train'][ids],device='cuda').float()
    pixels=pixels.sub(127.5).div(127.5)
    lock=json.loads(Path('b50.lock.json').read_bytes())
    for path in ('model.py','data.py','telemetry_check.py'):
        assert sha(path)==lock[path]
    root=Path(file.stem)
    root.mkdir(exist_ok=True)
    for name in ('b50/s_static_0.pt','b50/s_frequency_0.pt'):
        checksum=lock[name]
        assert sha(name)==checksum
        ckpt=torch.load(name,map_location='cpu',weights_only=True)
        source=Mosaic(**ckpt['config']).set_map(ckpt['hard'])
        source.load_state_dict(ckpt['state'])
        torch.manual_seed(917)
        model=Mosaic(**dict(ckpt['config'],tasks=1))
        model.set_map(dict(ckpt['hard'],ids=ckpt['hard']['ids'][0],tasks=1))
        model.bank.load_state_dict(source.bank.state_dict())
        with torch.no_grad():
            model.head.weight.copy_(source.head.weight[0].T)
            model.head.bias.copy_(source.head.bias[0,0])
        model.cuda().eval()
        rows=[profile(model,pixels[:n]) for n in (1,512)]
        meets_thresholds=rows[0]['fraction_saved']>0.5 and rows[1]['fraction_saved']<0.5
        save(root/(Path(name).stem+'.json'),dict(source=name,source_sha=checksum,fit_ids=ids,
                                                batches=rows,meets_thresholds=meets_thresholds))
        print(name,[x['fraction_saved'] for x in rows],flush=True)
        del model,source


if __name__=='__main__':
    main(Path(sys.argv[1]))

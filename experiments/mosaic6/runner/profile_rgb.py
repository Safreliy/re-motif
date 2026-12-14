"""Measure development RGB throughput and numerical differences. No score."""
import os
os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
import sys, time, json, hashlib, shutil
from pathlib import Path
import torch
from torch import nn
import data
from queue_runner import save

def profile():
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.manual_seed(103)
    files=['../mosaic3-02c9c8d7/data/cifar-100-binary.tar.gz','../mosaic4-958a5278/cifar-10-binary.tar.gz']
    result=dict(start=time.time(),device=torch.cuda.get_device_name(),version=torch.__version__,
                free=shutil.disk_usage('.').free,rows=[])
    for k,f in zip(data.SHA,files):
        result[k]=hashlib.sha256(Path(f).read_bytes()).hexdigest()
        assert result[k]==data.SHA[k]
    dev=json.loads(Path('splits.json').read_bytes())['tasks']['c10']
    ids=sum([r[:20] for r in dev['support']['0']],[])
    x=data.read(files[0],'c100')[0]['train'][ids]
    rgb=torch.tensor(x,device='cuda').float()/127.5-1
    print(result,rgb.shape,rgb.mean().item())
    for width in (32,64):
        for groups in (1,width//4):
            modules=[nn.Conv2d(3,width,4,2,1)]
            for i in range(6):
                if i==3:
                    modules.append(nn.AvgPool2d(2))
                for j in range(3 if groups>1 else 1):
                    modules.extend([nn.Conv2d(width,width,3,1,1,groups=groups),nn.SiLU()])
                modules.extend([nn.Conv2d(width,width,1),nn.BatchNorm2d(width),nn.SiLU()])
            m=nn.Sequential(*modules,nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(width,5)).cuda()
            for b in (32,128,320):
                ref=None
                for fmt in (torch.contiguous_format,torch.channels_last):
                    m.to(memory_format=fmt)
                    batch=rgb[torch.arange(b,device='cuda')%len(rgb)].contiguous(memory_format=fmt)
                    torch.cuda.reset_peak_memory_stats()
                    for i in range(205):
                        if i==5:
                            torch.cuda.synchronize()
                            start=time.perf_counter()
                        m.zero_grad(set_to_none=True)
                        y=m(batch)
                        y.square().mean().backward()
                    torch.cuda.synchronize()
                    dt=time.perf_counter()-start
                    val=torch.cat([y.detach().flatten(),*(p.grad.flatten() for p in m.parameters())])
                    if ref is None: ref=val
                    row=dict(width=width,groups=groups,b=b,format=str(fmt),steps=200,
                             sec=dt,ips=200*b/dt,peak=torch.cuda.max_memory_allocated(),
                             max_diff=(val-ref).abs().max().item())
                    print(row)
                    result['rows'].append(row)
                    save(Path(sys.argv[1]).with_suffix('.json'),result)
if __name__=='__main__':
    profile()

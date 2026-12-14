"""Performance of actual component calls, eager vs CUDA graph."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import time, json, sys, torch, data, model, protocol
from pathlib import Path
from queue_runner import save
from torch.nn.functional import cross_entropy
torch.use_deterministic_algorithms(True)
torch.backends.cudnn.deterministic=True
torch.backends.cudnn.allow_tf32=False
model.F.adaptive_avg_pool2d=lambda x,p: model.F.avg_pool2d(x,8//p)
t=protocol.load_tasks('splits.json')
ids=sum(protocol.ids(t,'c10',20,0),[])
rgb=torch.tensor(data.read('../mosaic3-02c9c8d7/data/cifar-100-binary.tar.gz','c100')[0]['train'][ids],device='cuda').float()/127.5-1
rows=[]
for inner in ('identity','silu'):
    for b in (64,256,512,128):
        for w in (64,48):
            x=rgb[torch.arange(b,device='cuda')%len(rgb)].contiguous()
            y=torch.arange(b,device='cuda')%5
            for capture in (False,True):
                m=model.build(dict(width=w,inner=inner),0).cuda().add_task('c10',5,42)
                optim=torch.optim.AdamW(m.parameters(),lr=0.001,fused=True,capturable=True)
                def step():
                    optim.zero_grad(set_to_none=True)
                    loss=cross_entropy(m(x,'c10'),y)
                    loss.backward()
                    optim.step()
                    return loss
                stream=torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(10): step()
                    if capture:
                        g=torch.cuda.CUDAGraph()
                        with torch.cuda.graph(g,stream=stream):
                            loss=step()
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    start=time.perf_counter()
                    for _ in range(180):
                        if capture: g.replay()
                        else: loss=step()
                    torch.cuda.synchronize()
                    dt=time.perf_counter()-start
                    if not capture: ref=m.export()['state']
                    diff=max(float((v-ref[k]).abs().max()) for k,v in m.export()['state'].items())
                    row=dict(inner=inner,b=b,w=w,graph=capture,ms=dt*1000/180,ips=b*180/dt,
                             peak=torch.cuda.max_memory_allocated(),diff=diff,loss=loss.item())
                    print(row)
                    rows.append(row)
                    save(Path(sys.argv[1]).with_suffix('.json'),rows)

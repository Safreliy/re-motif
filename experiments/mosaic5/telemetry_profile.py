"""Numerical and throughput probe on source fit, no optimizer or saved weight changes."""
from pathlib import Path
import json,sys,time
import torch
from torch.nn import functional as F
from model import Mosaic
from trainer import data,A100,take,save,sha

def main(plan):
    spec=json.loads(plan.read_bytes())
    assert sha('splits.json')==spec['splits']
    tasks=json.loads(Path('splits.json').read_bytes())['tasks']
    bank={'c100':{'train':torch.as_tensor(data.read(A100,'c100')[0]['train'],device='cuda').float().sub_(127.5).div_(127.5)}}
    rows=[tasks[f'c{i:02d}'] for i in range(10)]
    fit=[take(bank,t,t['fit']) for t in rows]
    torch.manual_seed(777)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    root=Path(plan.stem)
    root.mkdir(exist_ok=True)
    results=[]
    for src in spec['sources']:
        d=torch.load(src,map_location='cpu',weights_only=True)
        m=Mosaic(**d['config']).set_map(d['hard'])
        m.load_state_dict(d['state'])
        m.cuda().train()
        for b in (16,32,64,128):
            idx=[torch.randperm(len(x),device='cuda')[:b] for x,y,_ in fit]
            x=torch.stack([r[0][i] for r,i in zip(fit,idx)])
            y=torch.stack([r[1][i] for r,i in zip(fit,idx)])
            for dtype in (torch.float32,torch.bfloat16,torch.float16):
                def step():
                    m.zero_grad(set_to_none=True)
                    with torch.autocast('cuda',dtype=dtype,enabled=dtype!=torch.float32):
                        z=m(x)
                        loss=F.cross_entropy(z.flatten(0,1),y.flatten())
                    loss.backward()
                    return z.detach().float()
                z=step()
                g=m.routes.grad.flatten().clone()
                if dtype==torch.float32:
                    ref,grad=z,g
                row=dict(source=src,batch_per_task=b,dtype=str(dtype),n=b*10,
                         pred_changes=(ref.argmax(-1)!=z.argmax(-1)).sum().item(),
                         max_abs=(z-ref).abs().max().item(),
                         rel_grad=((g-grad).norm()/grad.norm()).item(),
                         cosine=F.cosine_similarity(grad,g,dim=0).item())
                for _ in range(10):
                    step()
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start=time.perf_counter()
                for _ in range(100):
                    step()
                torch.cuda.synchronize()
                row.update(images_s=b*1000/(time.perf_counter()-start),peak_bytes=torch.cuda.max_memory_allocated())
                results.append(row)
                print(row)
                save(root/'profile.json',results)

if __name__=='__main__':
    main(Path(sys.argv[1]))

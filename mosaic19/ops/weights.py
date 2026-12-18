"""Layer zero weight-only diagnostic. No inference claims."""
import torch,json,os,time
from pathlib import Path
from mosaic19.model19 import load_experts
from mosaic19.controls import quant
torch.cuda.synchronize()
start=time.monotonic()
weights=load_experts('model',0)
rows=[]
for name,w in zip(('gate','up','down'),weights):
    for bits in (2,3,4):
        norms=[]
        for b in w.split(8):
            q=quant(b,bits)
            norms.append(torch.stack(((q.float()-b).square().sum((1,2)),b.float().square().sum((1,2)))))
        err,norm=torch.cat(norms,1)
        ratios=(err/norm).sqrt()
        rows.append(dict(matrix=name,bits=bits,group=128,n=len(norm),relative_frobenius=(err.sum()/norm.sum()).sqrt().item(),worst_expert=int(ratios.argmax()),worst_relative=ratios.max().item(),payload=w.numel()*bits//8+w.numel()//64))
        print(rows[-1])
result=dict(pid=os.getpid(),gpu=torch.cuda.get_device_name(),seconds=time.monotonic()-start,allocated=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved(),rows=rows)
Path('summaries/ops_weights.json').write_text(json.dumps(result))

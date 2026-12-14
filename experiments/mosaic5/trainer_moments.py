"""Measure full-support shift before/after hard rerouting without BN updates."""
import json,sys
from pathlib import Path
import torch
import torch.nn.functional as F
from model import Mosaic
from trainer import save,sha,take,data,A100

@torch.no_grad()
def measure(m,x,y):
    stats = []
    def record(layer,inputs):
        z = inputs[0].float()
        var,mean = torch.var_mean(z,dim=(0,2,3),correction=0)
        scale = (layer.running_var+layer.eps).sqrt()
        stats.append(torch.stack([((mean-layer.running_mean)/scale).square().mean().sqrt(),
                                  ((var+layer.eps).sqrt()/scale-1).square().mean().sqrt()]))
    hooks = [bn.register_forward_pre_hook(record) for bn in m.bank.norm]
    try:
        logits = m(x)
    finally:
        for h in hooks:
            h.remove()
    return dict(moments=torch.stack(stats).tolist(),ce=F.cross_entropy(logits,y).item(),
                acc=(logits.argmax(1)==y).float().mean().item())

def main(plan):
    p = json.loads(plan.read_bytes())
    assert sha('splits.json')==p['splits']
    tasks=json.loads(Path('splits.json').read_bytes())['tasks']
    bank={'c100':{'train':torch.as_tensor(data.read(A100,'c100')[0]['train'],device='cuda').float().sub_(127.5).div_(127.5)}}
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    root=Path(plan.stem)
    root.mkdir(exist_ok=True)
    for job in p['jobs']:
        t=tasks[job['task']]
        assert t['split']=='validation'
        x,y,_=take(bank,t,[r[:job['k']] for r in t['support'][str(job['support'])]])
        xt,yt,_=take(bank,t,t['hold'])
        d=torch.load(Path(p['source'])/(job['id']+'.pt'),map_location='cpu',weights_only=True)
        m=Mosaic(**d['config']).set_map(d['hard'])
        m.load_state_dict(d['state'])
        m.cuda().eval()
        after=measure(m,x,y)
        val=measure(m,xt,yt)
        m.set_map(d['base'])
        before=measure(m,x,y)
        # The adapted head belongs to the final map, so only use initial moments.
        save(root/(job['id']+'.json'),dict(id=job['id'],initial=before['moments'],support=after,validation=val))

if __name__=='__main__':
    main(Path(sys.argv[1]))

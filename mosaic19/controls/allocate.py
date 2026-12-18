"""Multiple-choice knapsack for layer-local expert bit allocation."""
import argparse
import json
from pathlib import Path
import torch
from . import metrics, predict, quant_budget
from .adaptive import load


def cost(bits):
    # Unit = bytes for one eighth bit over an expert. Group 128 scale = 1 unit.
    return bits*8+1 if bits else 0


def allocate(losses,limit):
    """Exact for the additive proxy, deterministic tie break by lower bits."""
    choices = sorted(losses)
    values = torch.stack([losses[q].cpu().double() for q in choices],dim=1)
    assert choices[0]==0 and torch.isfinite(values).all()
    dp = torch.zeros(limit+1,dtype=torch.float64)
    back = []
    for row in values:
        costs = torch.full((len(row),limit+1),float('inf'),dtype=torch.float64)
        for j,b in enumerate(choices):
            c = cost(b)
            if c<=limit:
                costs[j,c:] = dp[:limit+1-c]+row[j]
        dp,take = costs.min(0)
        back.append(take.byte())
    result = []
    for take in reversed(back):
        q = choices[int(take[limit])]
        result.append(q)
        limit -= cost(q)
    return result[::-1]


@torch.inference_mode()
def run(layer,root,tag):
    from mosaic19.model19 import load_experts
    torch.set_num_threads(1)
    weights = load_experts('model',layer,device='cuda')
    e,m,h = weights[0].shape
    assert (e,m,h)==(256,512,2048)
    num = e*m*h*3
    source = num + 4*num//16384
    unit = num//(e*64)
    limit = 80*cost(4)+112*cost(3)
    (x,ids,p,y),docs,sha = load(Path(root)/f'L{layer:02}_calibration.pt')
    (a,route,prob,ref),devdocs,devsha = load(Path(root)/f'L{layer:02}_dev.pt')
    assert not set(docs).intersection(devdocs)
    losses = {}
    def collect(q,out):
        err = (out.float()-y.float()).square().sum(-1)*p.float().square()
        losses[q] = torch.zeros(e,dtype=torch.float64).scatter_add_(
            0,ids.flatten().cpu(),err.flatten().cpu().double())
    collect(0,torch.zeros_like(y))
    outputs = {}
    for q,steps in [(2,5),(3,4),(4,2),(5,2),(6,2)]:
        ws,meta = quant_budget(weights,num*q//8+2*num//128,128,steps)
        assert meta['bytes']==unit*cost(q)*e
        collect(q,predict(ws,x,ids))
        outputs[q] = predict(ws,a,route)
        del ws
    plan = {}
    order = losses[0].argsort(descending=True,stable=True)
    for n4,n3,n2 in [(80,112,0),(55,145,0),(84,74,48),(0,138,118)]:
        bits = torch.zeros(e,dtype=torch.long)
        bits[order[:n4]]=4
        bits[order[n4:n4+n3]]=3
        bits[order[n4+n3:n4+n3+n2]]=2
        plan[f'energy_{n4}_{n3}_{n2}'] = bits.tolist()
    for top in [4,6]:
        local = {q:r for q,r in losses.items() if q<=top}
        pooled = {q:r.sum()/losses[0].sum()*losses[0] for q,r in local.items()}
        plan[f'dp{top}'] = allocate(local,limit)
        plan[f'pooled{top}'] = allocate(pooled,limit)
    path = Path(f'summaries/controls_L{layer:02}_allocate{tag}_dev.jsonl')
    with path.open('w',encoding='utf8') as f:
        for name,bits in plan.items():
            selected = torch.tensor(bits,device=a.device)[route]
            pred = torch.zeros_like(ref)
            for q,z in outputs.items():
                mask = selected==q
                pred[mask] = z[mask]
            size = sum(map(cost,bits))*unit+e
            assert size<=source//3
            row = dict(layer=layer,split='dev',method=name,bytes=size,
                       source_bytes=source,ratio=source/size,n=len(a),sha256=devsha,
                       calibration_sha256=sha,calibration_n=len(x),bits=bits,
                       counts={q:bits.count(q) for q in losses},
                       dropped_assignments=int((selected==0).sum()),
                       **metrics(pred,ref,prob,devdocs,route))
            print(json.dumps(row,allow_nan=False),file=f,flush=True)
            print(name,size,row['counts'],row['moe_nmse'],flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--layer',type=int,default=0)
    parser.add_argument('--root',default='data/full')
    parser.add_argument('--tag',default='')
    run(**vars(parser.parse_args()))

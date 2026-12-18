"""Allocate a fixed payload across experts using held-out calibration gains."""
import argparse
import hashlib
import json
from pathlib import Path
import torch
from . import metrics, predict, quant_budget


def select(ids,p,ref,low,high,e,count):
    # Independent expert approximation to the reduction in mixture SSE.
    score = (low.float()-ref.float()).square().sum(-1)
    score -= (high.float()-ref.float()).square().sum(-1)
    def reduce(a):
        return torch.zeros(e,device=a.device).scatter_add_(0,ids.flatten(),a.flatten())
    weighted = reduce(score*p.float().square())
    energy = reduce(ref.float().square().sum(-1)*p.float().square())
    return {name:gain.argsort(descending=True,stable=True)[:count]
            for name,gain in [('gain',weighted),('energy',energy),
                              ('frequency',reduce(torch.ones_like(p,dtype=torch.float32)))]}


def load(path):
    with path.open('rb') as f:
        sha = hashlib.file_digest(f,'sha256').hexdigest()
    data = torch.load(path,map_location='cpu',weights_only=True)
    return [data[key][:8192].cuda() for key in ('x','ids','p','y')],list(data['doc'][:8192]),sha


@torch.inference_mode()
def run(layer,root,tag):
    from mosaic19.model19 import load_experts
    weights = load_experts('model',layer,device='cuda')
    e,m,h = weights[0].shape
    assert (e,m,h)==(256,512,2048)
    num = e*m*h*3
    source = num + 4*num//16384
    budget = source//3
    metadata = e # one uint8 per expert
    report = Path(f'summaries/controls_L{layer:02}_adaptive{tag}_dev.jsonl')
    (x,ids,p,y),docs,sha = load(Path(root)/f'L{layer:02}_calibration.pt')
    (a,route,prob,ref),devdocs,devsha = load(Path(root)/f'L{layer:02}_dev.pt')
    assert not set(docs).intersection(devdocs)
    def outputs(bits):
        ws,size = quant_budget(weights,num*bits//8+2*num//128,128,{2:5,3:4}[bits])
        return predict(ws,x,ids),predict(ws,a,route),size['bytes']
    low,devlow,small = outputs(2)
    high,devhigh,large = outputs(3)
    cost = (large-small)//e
    count = (budget-small-metadata)//cost
    size = small+metadata+count*cost
    assert 0<count<e and size<=budget<size+cost
    choices = select(ids,p,y,low,high,e,count)
    choices['random'] = torch.randperm(e,generator=torch.Generator().manual_seed(1901))[:count]
    with report.open('w',encoding='utf8') as f:
        def save(name,pred,size,chosen):
            row = dict(layer=layer,split='dev',method=name,bytes=size,budget=budget,
                       source_bytes=source,ratio=source/size,n=len(a),sha256=devsha,
                       calibration_sha256=sha,calibration_n=len(x),q3_ids=chosen,
                       **metrics(pred,ref,prob,devdocs,route))
            print(json.dumps(row,allow_nan=False),file=f,flush=True)
            print(name,size,row['expert_nmse'],row['moe_nmse'],flush=True)
        save('q2',devlow,small,[])
        save('q3',devhigh,large,list(range(e)))
        for name,ordered in choices.items():
            for n in (64,96,count):
                chosen = ordered[:n]
                mask = torch.zeros(e,dtype=torch.bool,device=a.device)
                mask[chosen.to(a.device)]=True
                pred = torch.where(mask[route,None],devhigh,devlow)
                save(name if n==count else f'{name}{n}',pred,small+metadata+n*cost,chosen.tolist())


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--layer',type=int,default=0)
    parser.add_argument('--root',default='data')
    parser.add_argument('--tag',default='')
    run(**vars(parser.parse_args()))

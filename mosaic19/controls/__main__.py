import argparse
import hashlib
import json
import time
from pathlib import Path
import torch
from . import metrics, predict, projected, quant_budget, shared_vectors


@torch.inference_mode()
def run(layer, mode, split, limit):
    from mosaic19.model19 import load_experts
    path = Path(f'data/L{layer:02}_{split}.pt')
    with path.open('rb') as f:
        digest = hashlib.file_digest(f,'sha256').hexdigest()
    data = torch.load(path,map_location='cpu',weights_only=True)
    x,ids,p,y = (data[k][:limit].cuda() for k in ('x','ids','p','y'))
    docs = list(data['doc'][:limit])
    del data
    assert ids.shape == p.shape and len(x) == len(docs)
    weights = load_experts('model',layer,device='cuda')
    e,m,h = weights[0].shape
    assert (e,m,h) == (256,512,2048)
    num = 3*e*m*h
    source = num + 4*num//(128*128)
    out = Path(f'summaries/controls_L{layer:02}_{mode}_{split}.jsonl')
    out.parent.mkdir(exist_ok=True)
    with out.open('w',encoding='utf8') as f:
        def measure(name, build, target=None):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            ws, meta = build()
            torch.cuda.synchronize()
            mid = time.perf_counter()
            pred = predict(ws,x,ids)
            torch.cuda.synchronize()
            end = time.perf_counter()
            res = metrics(pred,y,p,docs,ids)
            row = dict(layer=layer, split=split, n=len(x), sha256=digest,
                       method=name, source_bytes=source, budget=target,
                       ratio=source/meta['bytes'], build_s=mid-start,
                       eval_s=end-mid, peak_alloc=torch.cuda.max_memory_allocated(),
                       peak_reserved=torch.cuda.max_memory_reserved(), **meta, **res)
            print(json.dumps(row,allow_nan=False),file=f,flush=True)
            print(name,meta['bytes'],res['expert_nmse'],res['moe_nmse'],flush=True)
            if name=='identity' and max(res['expert_nmse'],res['moe_nmse'])>1e-4:
                raise ValueError('check teacher identity')
        measure('identity',lambda:(weights,dict(bytes=source)))
        if mode in ('quick','all'):
            for bits, steps in [(2,5),(4,2),(3,4),(8,0)]:
                budget = num*bits//8 + 2*num//128
                measure(f'q{bits}',lambda:quant_budget(weights,budget,128,steps))
        if mode in ('matched','all'):
            for k in (64,32,80,128):
                # BF16 bank + int64 IDs and float coefficients, S=2
                target = 6*k*m*h + 12*e*2
                measure(f'mixed{k}',lambda:quant_budget(weights,target),target)
            torch.cuda.synchronize()
            start = time.perf_counter()
            vec = shared_vectors(weights)
            torch.cuda.synchronize()
            elapsed = time.perf_counter()-start
            def svd():
                ws,meta = projected(weights,vec,target)
                return ws,dict(eigh_s=elapsed,**meta)
            for k in (64,32,80,128):
                target = 6*k*m*h + 12*e*2
                measure(f'shared{k}',svd,target)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--layer',type=int,default=0)
    parser.add_argument('--mode',choices=['quick','matched','all'],default='all')
    parser.add_argument('--split',choices=['dev','calibration','test'],default='dev')
    parser.add_argument('--limit',type=int,default=8192)
    run(**vars(parser.parse_args()))

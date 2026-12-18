"""Reconstruct BF16 router and distinguish cutoff ties from strict inversions."""
import argparse
import json
from pathlib import Path
import torch
from .audit import Raw, digest, rel


def compare(x,w,ids,p,lengths=None):
    if lengths:
        logits = torch.cat([torch.nn.functional.linear(d,w) for d in x.split(lengths)]).float()
    else:
        logits = (x@w.T).float()
    probs = logits.softmax(dim=-1)
    val, top = torch.topk(probs,8,dim=-1)
    selected = probs.gather(1,ids)
    omitted = probs.scatter(1,ids,-1.)
    gap = omitted.amax(1)-selected.amin(1)
    matched = (ids[:,:,None]==top[:,None,:]).any(2)
    bad = ~matched.all(1)
    result = dict(slots=ids.numel(),missing=int((~matched).sum()),tokens=len(x),
                  mismatch=int(bad.sum()),exact_cutoff_ties=int((bad & gap.eq(0)).sum()),
                  strict_inversions=int((gap>0).sum()),max_inversion=float(gap.clamp_min(0).max()),
                  probability_rel=rel((selected/selected.sum(1,keepdim=True)).bfloat16().float(),p))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--layer',type=int,default=0)
    parser.add_argument('--data',type=Path,default=Path('data'))
    parser.add_argument('--tag',default='full')
    parser.add_argument('--gpu',action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(3)
    raw = Raw(Path('model'))
    layer = args.layer
    w = raw.load(f'model.language_model.layers.{layer}.mlp.gate.weight','BF16',(256,2048))
    results = {}
    for split in ('train','calibration','dev'):
        path = args.data/f'L{layer:02}_{split}.pt'
        a = torch.load(path,map_location='cpu',weights_only=True,mmap=True)
        rows = dict(sha256=digest(path))
        for device in (['cpu','cuda'] if args.gpu else ['cpu']):
            x,ids,p = [a[k].to(device) for k in ('x','ids','p')]
            rows[device] = compare(x,w.to(device),ids,p)
            if device=='cuda':
                from itertools import groupby
                lengths = [len(list(g)) for _,g in groupby(a['doc'])]
                rows['cuda_by_doc'] = compare(x,w.to(device),ids,p,lengths)
                old = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
                try:
                    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
                    rows['cuda_full_acc'] = compare(x,w.to(device),ids,p)
                finally:
                    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = old
        results[split] = rows
        print(split,rows)
        del a
    Path(f'summaries/router_L{layer:02}_{args.tag}.json').write_text(json.dumps(results))


if __name__=='__main__':
    main()

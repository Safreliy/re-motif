"""Compare actual packed execution with independent Q2/Q3 controls on real routes."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import torch

from .packed import Experts
from ..model19 import load_experts


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--layer',type=int,default=0)
    args = parser.parse_args()
    key = f'L{args.layer:02}'
    results = Path('summaries')
    path = results/f'controls_{key}_adaptive_dev.jsonl'
    methods = {row['method']:row for row in map(json.loads,path.read_text().splitlines())}
    src = Path('data')/f'{key}_dev.pt'
    with src.open('rb') as f:
        sha = hashlib.file_digest(f,'sha256').hexdigest()
    data = torch.load(src,map_location='cpu',weights_only=True)
    x,ids,p,y = (data[k].cuda() for k in ('x','ids','p','y'))
    ref = (p[...,None]*y.float()).sum(1)
    g,u,d = load_experts('model',args.layer,'cuda')
    gu = g.as_strided((256,1024,2048),g.stride())
    rows = []
    for method in ('q2','energy64','energy96','energy','q3'):
        if method not in methods:
            continue
        item = methods[method]
        assert item['sha256']==sha
        selected = item['q3_ids'] if method.startswith('energy') else None
        bits = 3 if method=='q3' else 2
        torch.cuda.reset_peak_memory_stats()
        m = Experts(gu,d,bits,selected=selected)
        payload = sum(t.numel()*t.element_size() for t in m.buffers())
        expected = 256*3*2048*512*(bits*16+2)//128
        if selected:
            expected += 512+len(selected)*393216
        assert payload==expected
        warm = m(x,ids,p)
        single = m(x[:1],ids[:1],p[:1])
        single_err = (warm[:1].float()-single.float()).norm()/warm[:1].float().norm()
        timings = []
        for _ in range(3):
            torch.cuda.synchronize()
            start = time.perf_counter()
            out = m(x,ids,p)
            torch.cuda.synchronize()
            timings.append((time.perf_counter()-start)*1000)
        nmse = ((out.float()-ref).square().sum()/ref.square().sum()).item()
        row = dict(method=method,n=len(x),sha256=sha,bytes=payload,ratio=805502976/payload,
                   packed_nmse=nmse,control_nmse=item['moe_nmse'],first_decode_rel_l2=single_err.item(),
                   ms=timings,peak_allocated=torch.cuda.max_memory_allocated(),
                   peak_reserved=torch.cuda.max_memory_reserved())
        print(row,flush=True)
        rows.append(row)
        (results/f'packed_{key}.json').write_text(json.dumps(rows,allow_nan=False),encoding='utf8')
        del m


if __name__ == '__main__':
    main()

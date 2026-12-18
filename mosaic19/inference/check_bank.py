"""GPU comparison of packed B3 union vs bank.Bank from the same checkpoint."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import time
import torch

from .bank import from_file
from ..bank import Bank


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--layer',type=int,default=0)
    parser.add_argument('--bank',default='K192_S2_R0_q4x80')
    parser.add_argument('--cap',type=int,default=0)
    parser.add_argument('--data',default='data')
    a = parser.parse_args()
    name = f'L{a.layer:02}_{a.bank}'
    path = Path('runs/bank')/(name+'.pt')
    source = Path(a.data)/f'L{a.layer:02}_dev.pt'
    log = {}
    for k,f in [('bank_sha256',path),('dev_sha256',source)]:
        with f.open('rb') as handle:
            log[k] = hashlib.file_digest(handle,'sha256').hexdigest()
    data = torch.load(source,map_location='cpu',weights_only=True)
    x,ids,p,y = (data[k].cuda() for k in ('x','ids','p','y'))
    reference = (y.float()*p[...,None]).sum(1)
    del y,data
    expanded = Bank(path)
    standard = expanded(x,ids,p)
    log['expanded_nmse'] = ((standard.float()-reference).square().sum()/reference.square().sum()).item()
    del expanded
    torch.cuda.empty_cache()
    m = from_file(path,cap=a.cap)
    log['cap'] = a.cap
    log['active'] = m.aggregate(ids,p).ne(0).sum(1).float().mean().item()
    log['backing_bytes'] = m.gain.untyped_storage().nbytes()
    if a.cap:
        name += f'_cap{a.cap}'
    log['payload'] = sum(t.nbytes for t in m.buffers())
    log['file_bytes'] = path.stat().st_size
    log['timings'] = []
    for n in (1, min(256,len(x)),len(x)):
        args = x[:n],ids[:n],p[:n]
        m(*args)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()
        times = []
        for _ in range(5):
            start = time.perf_counter()
            out = m(*args)
            torch.cuda.synchronize()
            times.append((time.perf_counter()-start)*1000)
        peak = torch.cuda.max_memory_allocated()
        rel = (out.float()-standard[:n]).norm()/standard[:n].float().norm()
        nmse = (out.float()-reference[:n]).square().sum()/reference[:n].square().sum()
        log['timings'].append(dict(tokens=n,median_ms=statistics.median(times),times=times,
                                  extra_peak=peak-before,rel_l2=rel.item(),nmse=nmse.item()))
        del out
    line = json.dumps(log,allow_nan=False)
    print(line)
    (Path('summaries')/f'packed_bank_{name}.json').write_text(line,encoding='utf8')


if __name__=='__main__':
    main()

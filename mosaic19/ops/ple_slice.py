"""Early codec smoke, restricted to the PLE rows in LFS shard 1."""
import json,time,os,re
from pathlib import Path
import torch
from mosaic19.model19 import Store,BASE
from mosaic19.ple import PLETable,encode,gather
from mosaic19.ple.probe import documents

@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    docs=documents()
    ids=torch.cat([idx.flatten() for split,_,idx in docs if split=='dev'])
    with Store('model') as store:
        prefix=PLETable.prefix
        scale=store.get(prefix+'weight_scale').item()
        parts={int(k.split('shard_')[1].split('.')[0]):k for k,v in store.index.items()
               if k.startswith(prefix+'shard_') and v.startswith('model-00001-')}
        report=dict(pid=os.getpid(),parts=sorted(parts),scale=scale,dev_total=len(ids),metrics=[])
        for bits in [1,2,3,4]:
            torch.cuda.reset_peak_memory_stats()
            total=errors=ref=sec=size=unique=0
            for i,k in sorted(parts.items()):
                raw=store.get(k).view(torch.uint8)
                n=len(raw)
                assert n==PLETable.shard_rows
                local=ids[ids//n==i]-i*n
                if len(local)==0: continue
                reference=raw[local].view(torch.float8_e4m3fn).bfloat16()*scale
                packed=torch.empty(n,16*bits,device='cuda',dtype=torch.uint8)
                scales=torch.empty(n,1,device='cuda',dtype=torch.bfloat16)
                torch.cuda.synchronize()
                start=time.perf_counter()
                for offset in range(0,n,16384):
                    sl=slice(offset,offset+16384)
                    w=raw[sl].cuda().view(torch.float8_e4m3fn).bfloat16()*scale
                    packed[sl],scales[sl]=encode(w,bits)
                torch.cuda.synchronize()
                sec+=time.perf_counter()-start
                decoded=gather(packed,scales,local.cuda(),bits).cpu()
                errors+=(decoded.float()-reference.float()).square().sum().item()
                ref+=reference.float().square().sum().item()
                total+=len(local)
                unique+=len(local.unique())
                size+=packed.nbytes+scales.nbytes
                del packed,scales
            report['metrics'].append(dict(bits=bits,rows=total,unique=unique,relative_l2=(errors/ref)**.5,seconds=sec,bytes=size,peak=torch.cuda.max_memory_allocated()))
            print(report['metrics'][-1])
    Path('summaries/ops_ple_slice.json').write_text(json.dumps(report))
if __name__=='__main__': main()

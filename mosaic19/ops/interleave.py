"""Check order effects in packed bank timings on the same GPU and same routed inputs."""
import json,os,time,statistics,subprocess
from pathlib import Path
import torch
from mosaic19.inference.bank import from_file

def clocks():
    return subprocess.check_output(['nvidia-smi','--query-gpu=clocks.sm,power.draw,memory.used,temperature.gpu','--format=csv,noheader,nounits'],text=True).strip()

@torch.inference_mode()
def main():
    d=torch.load('data/L00_dev.pt',map_location='cpu',weights_only=True)
    x,ids,p,y=[d[k].cuda() for k in ('x','ids','p','y')]
    target=(p[...,None]*y.float()).sum(1)
    banks={k:from_file(Path(f'runs/bank/L00_K{k}_S2_R0_all_q4x{q}.pt')) for k,q in [(176,131),(192,80)]}
    summary=dict(pid=os.getpid(),gpu=torch.cuda.get_device_name(),rows=[])
    for n in (1,128,256,1024):
        args=x[:n],ids[:n],p[:n]
        for _ in range(4):
            for m in banks.values(): m(*args)
        torch.cuda.synchronize()
        stats={k:[] for k in banks}
        errors={}
        row=dict(n=n,sm_mhz_watts_mib_c_before=clocks())
        torch.cuda.reset_peak_memory_stats()
        for _ in range(8):
            for k in (176,192,192,176):
                torch.cuda.synchronize()
                t=time.perf_counter()
                out=banks[k](*args)
                torch.cuda.synchronize()
                stats[k].append((time.perf_counter()-t)*1000)
                if k not in errors:
                    errors[k]=((out.float()-target[:n]).square().sum()/target[:n].square().sum()).item()
        row.update(sm_mhz_watts_mib_c_after=clocks(),ms=stats,median_ms={k:statistics.median(v) for k,v in stats.items()},nmse=errors,peak=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved())
        summary['rows'].append(row)
        print(n,row['median_ms'])
    Path('summaries/ops_interleave.json').write_text(json.dumps(summary))
if __name__=='__main__': main()

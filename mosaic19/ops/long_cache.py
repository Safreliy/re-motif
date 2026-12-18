"""Partial-network cache trial. No LM head, no token generation and no TTFT claims."""
from types import SimpleNamespace
from pathlib import Path
import os,sys,json,torch
from mosaic19.inference.run import load,now,memory,timed_prompt,cache_bytes,snapshot

@torch.inference_mode()
def main(depth):
    torch.manual_seed(1901)
    args=SimpleNamespace(model='model',depth=depth,dense=4,bits=2,dp=False,bank=None,upgrade=0,
                         stream=True,cpu_layers=0,hot=False,ple_head=None,ple=1,contexts=[8200])
    path=Path(f'summaries/ops_cache{depth}.jsonl')
    def emit(event,**data):
        with path.open('a') as f:
            print(json.dumps(dict(event=event,pid=os.getpid(),depth=depth,**data,**memory()),allow_nan=False),file=f)
    ids=timed_prompt(args,emit)
    m,_=load(args,emit)
    for n in (2048,8192):
        for trial in range(-1,3):
            torch.cuda.reset_peak_memory_stats()
            cache=None
            start=now()
            for chunk in ids[:,:n].split(512,dim=1):
                output=m(input_ids=chunk,use_cache=True,cache=cache)
                cache=output.cache
            prefill=now()
            for j in range(n,n+8):
                output=m(input_ids=ids[:,j:j+1],use_cache=True,cache=cache)
                cache=output.cache
            end=now()
            assert torch.isfinite(output.last_hidden_state).all()
            emit('continuation',n=n,rep=trial,prefill_s=prefill-start,step_ms=1000*(end-prefill)/8,
                 seen=int(cache.get_seq_length()),storage=cache_bytes(cache),wddm=snapshot(),
                 rms=output.last_hidden_state.float().square().mean().sqrt().item())
            print(n,trial,prefill-start,(end-prefill)/8)
            del output,cache
if __name__=='__main__': main(int(sys.argv[1]))

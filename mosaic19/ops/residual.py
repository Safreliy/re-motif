"""L00: isolate changes to the routed branch and measure their propagation.
Everything except routed experts uses the fixed original teacher.
"""
import torch,json,hashlib,time,os
from pathlib import Path
from tokenizers import Tokenizer
from mosaic19.model19.teacher import Teacher
from mosaic19.inference.bank import from_file
from mosaic19.inference.packed import Experts

def energy(x):
    return x.float().square().sum().item()

def errors(out,ref):
    return [energy(a.float()-b.float()) for a,b in zip(out,ref)]

@torch.inference_mode()
def main():
    torch.manual_seed(1901)
    tokenizer=Tokenizer.from_file('model/tokenizer.json')
    tokenizer.no_padding()
    tokenizer.no_truncation()
    docs=[]
    for source in ('data','prose/data'):
        for line in Path(source,'dev.jsonl').read_text('utf8').splitlines():
            row=json.loads(line)
            ids=tokenizer.encode(row['text'],add_special_tokens=False).ids[:256]
            docs.append((source,row['id'],torch.tensor([ids])))
    t=Teacher()
    layer=t.layer(0)
    original=layer.mlp.experts
    states=[t.embed(ids) for _,_,ids in docs]
    results=[]
    ref=[]
    def run(key,m):
        layer.mlp.experts=m
        slot=[]
        hook=m.register_forward_hook(lambda mod,args,y:slot.append(y.detach().clone()))
        try:
            for i,(source,doc,ids) in enumerate(docs):
                slot.clear()
                h=states[i]
                out=t.step(layer,h.clone(),ids)
                assert len(slot)==1 and torch.isfinite(out).all()
                values=(slot[0],out-h,out)
                if key=='teacher': ref.append([v.clone() for v in values])
                diff=errors(values,ref[i])
                if key=='repeat': assert max(diff)==0,diff
                results.append(dict(model=key,source=source,doc=doc,n=ids.numel(),
                                 token_sha=hashlib.sha256(ids.numpy().tobytes()).hexdigest(),
                                 norm2=[energy(v) for v in ref[i]],err2=diff))
        finally:
            hook.remove()
            layer.mlp.experts=original
    run('teacher',original)
    run('repeat',original)
    order=json.loads(Path('summaries/energy_early.json').read_bytes())['order'][0]
    for k in [0,138]:
        run('q2_upgrade'+str(k),Experts(original.gate_up_proj,original.down_proj,2,selected=order[:k] or None))
    for k,q in [(176,131),(192,80)]:
        m=from_file(f'runs/bank/L00_K{k}_S2_R0_all_q4x{q}.pt')
        run(f'k{k}',m)
        m.cap=8
        run(f'k{k}_cap8',m)
        del m
    summary=dict(pid=os.getpid(),peak=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved(),
                 fields=['routed','layer_update_bf16','layer_output'],rows=results)
    Path('summaries/ops_residual.json').write_text(json.dumps(summary,allow_nan=False))
if __name__=='__main__': main()

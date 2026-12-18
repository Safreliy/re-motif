"""Uncached L00 from complete dev book prefixes; evaluate a routed branch in slices."""
import json,time,os,hashlib
from pathlib import Path
import torch
from tokenizers import Tokenizer
from mosaic19.model19.teacher import Teacher
from mosaic19.inference.bank import from_file
from mosaic19.inference.packed import Experts

@torch.inference_mode()
def main():
    tok=Tokenizer.from_file('model/tokenizer.json')
    tok.no_padding()
    tok.no_truncation()
    teacher=Teacher()
    layer=teacher.layer(0)
    orig=layer.mlp.experts
    captured=[]
    def save(module,args,out):
        captured.append((*args,out))
    hook=orig.register_forward_hook(save)
    order=json.loads(Path('summaries/energy_early.json').read_bytes())['order'][0]
    models={'mixed138':Experts(orig.gate_up_proj,orig.down_proj,2,selected=order[:138])}
    for k,q in ((176,131),(192,80)):
        models[str(k)]=from_file(f'runs/bank/L00_K{k}_S2_R0_all_q4x{q}.pt')
    rows=[]
    for line in Path('prose/data/dev.jsonl').read_text(encoding='utf8').splitlines():
        doc=json.loads(line)
        assert doc['split']=='dev'
        tokens=tok.encode(doc['text'],add_special_tokens=False).ids[:8192]
        ids=torch.tensor([tokens])
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t=time.perf_counter()
        out=teacher.step(layer,teacher.embed(ids),ids)
        torch.cuda.synchronize()
        elapsed=time.perf_counter()-t
        assert torch.isfinite(out).all() and len(captured)==1
        x,route,p,ref=captured.pop()
        assert len(x)==len(tokens)
        del out
        row=dict(doc=doc['id'],tokens=len(tokens),sha256=hashlib.sha256(ids.int().numpy().tobytes()).hexdigest(),
                 teacher_s=elapsed,peak=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved(),windows=[])
        for a,b in [(0,256),(256,2048),(2048,len(tokens))]:
            b=min(b,len(tokens))
            if a>=b: continue
            s=slice(a,b)
            window=dict(start=a,stop=b,ref=ref[s].float().square().sum().item(),errors={},
                        distinct=route[s].unique().numel(),slots=route[s].numel())
            for name,model in models.items():
                for cap in ([0] if name=='mixed138' else [0,8]):
                    model.cap=cap
                    result=torch.cat([model(x[j:min(j+512,b)],route[j:min(j+512,b)],p[j:min(j+512,b)]) for j in range(a,b,512)])
                    err=(result.float()-ref[s].float()).square().sum().item()
                    window['errors'][name+('_cap8' if cap else '')]=err
            row['windows'].append(window)
        print(row['doc'],row['tokens'],row['teacher_s'],row['peak'])
        rows.append(row)
        del x,route,p,ref
    hook.remove()
    Path('summaries/ops_long_routes.json').write_text(json.dumps(dict(rows=rows,pid=os.getpid()),allow_nan=False))
if __name__=='__main__': main()

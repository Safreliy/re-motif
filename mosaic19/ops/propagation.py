"""Paired L00 and L03 packed interventions through the first four official layers."""
from pathlib import Path
from tokenizers import Tokenizer
import os,hashlib,torch,json
from mosaic19.model19.teacher import Teacher
from mosaic19.inference.bank import from_file

@torch.inference_mode()
def run():
    t=Teacher()
    tok=Tokenizer.from_file('model/tokenizer.json')
    tok.no_padding()
    tok.no_truncation()
    docs=[]
    for src in ('data','prose/data'):
        for line in Path(src,'dev.jsonl').read_text(encoding='utf8').splitlines()[:4]:
            doc=json.loads(line)
            assert doc['split']=='dev'
            ids=tok.encode(doc['text'],add_special_tokens=False).ids[:256]
            docs.append((doc['id'],torch.tensor([ids])))
    states={'teacher':[t.embed(ids).cpu() for _,ids in docs]}
    entries=[]
    for i in range(4):
        layer=t.layer(i)
        teacher=layer.mlp.experts
        slot=[]
        def hook(mod,args,out):
            slot.append((args[0],out[2]))
        layer.mlp.gate.register_forward_hook(hook)
        ops={name:(name,None) for name in states}
        if i in (0,3):
            for k,q in [(176,131),(192,80)]:
                m=from_file(f'runs/bank/L{i:02}_K{k}_S2_R0_all_q4x{q}.pt')
                ops[f'only{i}_{k}']=('teacher',m)
                if i==3: ops[f'both_{k}']=(f'only0_{k}',m)
        after={}
        ref=[]
        for name,(base,bank) in ops.items():
            layer.mlp.experts=teacher if bank is None else bank
            after[name]=[]
            for j,((doc,ids),h) in enumerate(zip(docs,states[base],strict=True)):
                output=t.step(layer,h.cuda(),ids)
                assert len(slot)==1
                x,idx=slot.pop()
                after[name].append(output.cpu())
                if name=='teacher':
                    ref.append((x,idx,output))
                    continue
                x0,idx0,out0=ref[j]
                common=(idx.unsqueeze(-1)==idx0.unsqueeze(-2)).any(-1)
                error=lambda a,b:(a.float()-b.float()).square().sum().item()
                power=lambda a:a.float().square().sum().item()
                entries.append(dict(doc=doc,layer=i,model=name,n=idx.numel(),overlap=common.sum().item(),
                    x_error=error(x,x0),x_power=power(x0),error=error(output,out0),power=power(out0)))
        states=after
        del ref,layer,teacher,ops
        print('completed layer',i)
    records=dict(pid=os.getpid(),token_sha_i32={d:hashlib.sha256(ids.int().numpy().tobytes()).hexdigest() for d,ids in docs},
                 rows=entries,peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved())
    Path('summaries/ops_propagation.json').write_text(json.dumps(records,allow_nan=False))
if __name__=='__main__': run()

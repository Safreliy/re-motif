"""L00 paired prefixes: preserve token IDs, reset history, compare routed outputs."""
from pathlib import Path
import torch, json, hashlib, os
from tokenizers import Tokenizer
from mosaic19.model19.teacher import Teacher
from mosaic19.inference.bank import from_file

@torch.inference_mode()
def main():
    t=Teacher()
    layer=t.layer(0)
    tok=Tokenizer.from_file('model/tokenizer.json')
    tok.no_padding()
    tok.no_truncation()
    slot=[]
    def record(m,args,y):
        slot.append(tuple(a[-256:].clone() for a in (*args,y)))
    layer.mlp.experts.register_forward_hook(record)
    def observe(ids):
        t.step(layer,t.embed(ids),ids)
        assert len(slot)==1
        return slot.pop()
    banks={}
    for k,q in [(176,131),(192,80)]:
        meta=json.loads(Path(f'summaries/bank_L00_K{k}_S2_R0_all_q4x{q}.json').read_bytes())
        centers=torch.zeros(256,dtype=torch.bool,device='cuda')
        centers[meta['centers']]=True
        banks[k]=from_file(meta['path']),centers
    rows=[]
    for line in Path('prose/data/dev.jsonl').read_text(encoding='utf8').splitlines():
        doc=json.loads(line)
        assert doc['split']=='dev'
        ids=torch.tensor([tok.encode(doc['text'],add_special_tokens=False).ids[:4352]])
        for start in (0,256,1024,2048,3072,4096):
            prefix=ids[:,:start+256]
            assert prefix.size(1)==start+256
            span=prefix[:,-256:].contiguous()
            reset=observe(span)
            history=observe(prefix)
            if start==0: assert all(torch.equal(x,y) for x,y in zip(reset,history))
            overlap=(reset[1][:,:,None]==history[1][:,None,:]).any(-1)
            row=dict(doc=doc['id'],start=start,token_sha_i32=hashlib.sha256(span.int().numpy().tobytes()).hexdigest(),
                     overlap=overlap.float().mean().item(),x_rel=((history[0].float()-reset[0].float()).norm()/reset[0].float().norm()).item())
            for tag,(x,idx,p,y) in [('history',history),('reset',reset)]:
                item=dict(norm2=y.float().square().sum().item())
                for k,(bank,centers) in banks.items():
                    guess=bank(x,idx,p)
                    item[k]=dict(err2=(guess.float()-y.float()).square().sum().item(),
                                 omitted_p=(p.float()*~centers[idx]).sum().item()/len(x))
                row[tag]=item
            rows.append(row)
    Path('summaries/ops_context_pair.json').write_text(json.dumps(dict(rows=rows,pid=os.getpid()),allow_nan=False))

if __name__=='__main__': main()

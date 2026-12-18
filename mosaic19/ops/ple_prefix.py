"""Full-storage PLE control: change only the ngram table and trace downstream errors."""
import torch,json,os,time,hashlib,gc
from pathlib import Path
from tokenizers import Tokenizer
from mosaic19.model19.teacher import Teacher
from mosaic19.ple import PLETable,encode,decode
from mosaic19.inference.run import memory

@torch.inference_mode()
def main():
    t=Teacher()
    tok=Tokenizer.from_file('model/tokenizer.json')
    tok.no_padding()
    tok.no_truncation()
    docs=[]
    for src in ['data','prose/data']:
        for line in Path(src,'dev.jsonl').read_text(encoding='utf8').splitlines()[:4]:
            item=json.loads(line)
            assert item['split']=='dev'
            docs.append((item['id'],torch.tensor([tok.encode(item['text'],add_special_tokens=False).ids[:256]])))
    stats=dict(rows=[],memory={},pid=os.getpid(),token_sha_i32={doc:hashlib.sha256(ids.int().numpy().tobytes()).hexdigest() for doc,ids in docs})
    layer=t.layer(0)
    h0=[t.step(layer,t.embed(ids),ids).cpu() for _,ids in docs]
    del layer
    states={i:h0 for i in range(4)}
    for layer_id in (1,2,3):
        layer=t.layer(layer_id)
        slot=[]
        layer.mlp.gate.register_forward_hook(lambda mod,args,out:slot.append((args[0],out[2])))
        if layer_id==1:
            emb=layer.ple.ple_embedding
            exact=emb.ngram_embedding
            lookups=[]
            emb.register_forward_hook(lambda mod,args,out:lookups.append(out))
        refs=[]
        for bits in states:
            if layer_id==1:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                if bits:
                    free,_=torch.cuda.mem_get_info()
                    if free<9*2**30 and bits==3: raise RuntimeError('insufficient free VRAM')
                    torch.cuda.synchronize()
                    start=time.monotonic()
                    emb.ngram_embedding=PLETable('model',bits=bits)
                    torch.cuda.synchronize()
                    stats['memory'][bits]=dict(seconds=time.monotonic()-start,packed_bytes=sum(v.nbytes for v in emb.ngram_embedding.buffers()),**memory())
            new=[]
            for j,((doc,ids),h) in enumerate(zip(docs,states[bits],strict=True)):
                out=t.step(layer,h.cuda(),ids)
                x,idx=slot.pop()
                if layer_id==1:
                    fetched=lookups.pop().view(-1,128)
                    if bits:
                        expected=decode(*encode(refs[j][3],bits),bits)
                        torch.testing.assert_close(expected,fetched,atol=0,rtol=0)
                new.append(out.cpu())
                if not bits:
                    refs.append((out,x,idx,fetched if layer_id==1 else None))
                else:
                    base,x0,idx0,_=refs[j]
                    matches=(idx[:,:,None]==idx0[:,None,:]).any(-1)
                    stats['rows'].append(dict(doc=doc,layer=layer_id,bits=bits,
                        error=(out.float()-base.float()).square().sum().item(),power=base.float().square().sum().item(),
                        x_error=(x.float()-x0.float()).square().sum().item(),x_power=x0.float().square().sum().item(),
                        overlap=matches.sum().item(),slots=matches.numel()))
            states[bits]=new
            if layer_id==1:
                emb.ngram_embedding=exact
                gc.collect()
            print(layer_id,bits,memory())
        del layer,refs
    Path('summaries/ops_ple_prefix.json').write_text(json.dumps(stats,allow_nan=False))
if __name__=='__main__': main()

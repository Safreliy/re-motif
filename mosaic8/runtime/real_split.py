"""Full FiQA dev and PG diagnostic queries, fixed FP16 document index."""
from pathlib import Path
import json, torch, time, numpy as np
from transformers import AutoTokenizer,AutoModel
from mosaic8.search.evaluate import evaluate
from mosaic8.bank.verify import split
p='../bge-m3'
tok=AutoTokenizer.from_pretrained(p,local_files_only=True)
m=AutoModel.from_pretrained(p,local_files_only=True,weights_only=True,dtype=torch.float32,attn_implementation='sdpa').cuda().eval()
out=Path('real_a')
out.mkdir(exist_ok=True)
with torch.inference_mode():
 for dtype in [torch.float32,torch.float16]:
    m.to(dtype)
    for domain,name in [('fiqa','dev'),('pg','diag')]:
        base=Path('data')/domain
        path=base/(name+'.jsonl')
        texts=[json.loads(x)['text'] for x in path.open(encoding='utf8')]
        batches=[tok(texts[i:i+32],padding=True,truncation=True,max_length=96,return_tensors='pt').to('cuda') for i in range(0,len(texts),32)]
        def run():
            return torch.cat([torch.nn.functional.normalize(m(**x).last_hidden_state[:,0].float()) for x in batches]).cpu().numpy()
        D=np.load(Path('cache')/domain/'docs.npy')
        prefix=domain+'_'+str(dtype)
        ref=run()
        r=ref@D.T
        info=dict(base=evaluate(base/'docs.jsonl',path,D,ref,out/(prefix+'_base.jsonl')))
        for w,g in [(32,'contiguous'),(64,'contiguous'),(128,'contiguous'),(64,'activity_norm')]:
            errors=[]
            start=time.perf_counter()
            with split(m,w,g,errors): Q=run()
            key=str(w)+g
            seconds=time.perf_counter()-start
            s=Q@D.T
            info[key]=dict(metrics=evaluate(base/'docs.jsonl',path,D,Q,out/(prefix+'_'+key+'.jsonl')),seconds=seconds,max_delta=float(abs(s-r).max()),embedding_max=float(abs(ref-Q).max()),changed_chunk_top1=int((s.argmax(1)!=r.argmax(1)).sum()),errors=torch.stack(errors).view(-1,24,2).amax(0).tolist())
            print(prefix,key,info[key]['metrics'],seconds,info[key]['changed_chunk_top1'])
            (out/(prefix+'.json')).write_text(json.dumps(info,indent=2))

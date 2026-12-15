"""Build baseline embeddings, resume sorted batches and cache states after layer 20."""
import time, sys, hashlib, json, zipfile
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

@torch.inference_mode()
def encode(m,t,domain,split,rows,folder):
    folder.mkdir(exist_ok=True,parents=True)
    out=folder/(split+'.npy')
    start=time.perf_counter()
    h=hashlib.sha256()
    for r in rows:
        h.update(json.dumps([r['id'],r['text']],ensure_ascii=False).encode())
    n=len(rows)
    query=split!='docs'
    limit=96 if query else 256
    cfg=dict(count=n,sha_text=h.hexdigest(),limit=limit)
    meta=out.with_suffix('.json')
    if meta.exists() and json.loads(meta.read_text())['config']==cfg:
        print('Reuse',out);return
    toks=t([r['text'] for r in rows],truncation=True,max_length=limit)
    lengths=np.array(list(map(len,toks.input_ids)))
    order=np.argsort(lengths,kind='stable')
    vec=torch.empty(n,1024)
    if query:
        ids=torch.full((n,limit),t.pad_token_id,dtype=torch.long)
        mask=torch.zeros_like(ids)
        hidden=torch.zeros(n,limit,1024,dtype=torch.float16)
        state=[]
        hook=m.encoder.layer[19].register_forward_hook(lambda mod,a,o: state.append(o[0]))
    checkpoint=out.with_suffix('.partial')
    offset=0
    if not query and checkpoint.exists():
        ck=torch.load(checkpoint,weights_only=True)
        if ck['config']==cfg:
            vec=ck['vec']
            offset=ck['offset']
    print(domain,split,cfg,'avg',lengths.mean(),'offset',offset)
    torch.cuda.reset_peak_memory_stats()
    for i in range(offset,n,64):
        idx=order[i:i+64]
        batch=t.pad([dict(input_ids=toks.input_ids[k],attention_mask=toks.attention_mask[k]) for k in idx],padding=True,pad_to_multiple_of=8,return_tensors='pt')
        v=m(**batch.to('cuda')).last_hidden_state[:,0].float()
        vec[idx]=torch.nn.functional.normalize(v).cpu()
        if query:
            l=batch.input_ids.shape[1]
            ids[idx,:l]=batch.input_ids.cpu()
            mask[idx,:l]=batch.attention_mask.cpu()
            hidden[idx,:l]=state.pop().cpu()
        if not query and (i+64)%8192==0:
            tmp=checkpoint.with_suffix('.tmp')
            torch.save(dict(config=cfg,offset=i+64,vec=vec),tmp)
            tmp.replace(checkpoint)
            print(i+64,time.perf_counter()-start)
    if query:
        hook.remove()
        torch.save(dict(input_ids=ids,attention_mask=mask,hidden=hidden),out.with_suffix('.pt'))
    assert torch.isfinite(vec).all() and (vec.norm(dim=1)-1).abs().max()<1e-5
    np.save(out,vec.numpy())
    info=dict(config=cfg,elapsed=time.perf_counter()-start,resumed=offset,sha256=sha(out),size=out.stat().st_size,peak=torch.cuda.max_memory_allocated(),tokens=int(lengths.sum()))
    meta.write_text(json.dumps(info,indent=2))
    print(out,info)
    checkpoint.unlink(missing_ok=True)

def main():
    p='../bge-m3'
    t=AutoTokenizer.from_pretrained(p,local_files_only=True)
    m=AutoModel.from_pretrained(p,local_files_only=True,weights_only=True,dtype=torch.float16,attn_implementation='sdpa').cuda().eval()
    for domain in sys.argv[1:]:
        if domain=='raw':
            with zipfile.ZipFile('../fiqa.zip') as z:
                rows=[dict(id=str(r['_id']),text=r['text']) for r in map(json.loads,z.open('fiqa/corpus.jsonl'))]
            encode(m,t,'fiqa','docs',rows,Path('cache/fiqa'))
            continue
        for split in ['train','train2','dev','diag','docs','test']:
            path=Path('data')/domain/(split+'.jsonl')
            if path.exists():
                rows=list(map(json.loads,path.open(encoding='utf8')))
                encode(m,t,domain,split,rows,Path('cache')/domain)

if __name__=='__main__':
    main()

"""Calibration on FiQA train. Compare dense reference and accelerated encoder."""
import json,zipfile,torch,time,random
from pathlib import Path
from transformers import AutoModel,AutoTokenizer
p='../bge-m3'
t=AutoTokenizer.from_pretrained(p,local_files_only=True)
def sample(rows,n):
    return random.Random(174).sample([x['text'] for x in rows],n)
q=sample(map(json.loads,open('sample.jsonl')),256)
d=sample(map(json.loads,zipfile.ZipFile('../fiqa.zip').open('fiqa/corpus.jsonl')),4096)
info={}
@torch.inference_mode()
def vectors(rows,length):
    return torch.cat([torch.nn.functional.normalize(m(**t(rows[i:i+64],padding=True,truncation=True,max_length=length,return_tensors='pt').to('cuda')).last_hidden_state[:,0].float()) for i in range(0,len(rows),64)])
for impl,dtype in [('eager',torch.float32),('sdpa',torch.float32),('sdpa',torch.float16),('sdpa',torch.bfloat16)]:
    m=AutoModel.from_pretrained(p,local_files_only=True,weights_only=True,dtype=dtype,attn_implementation=impl).cuda().eval()
    start=time.perf_counter()
    x,y=vectors(q,96),vectors(d,256)
    s=x@y.T
    top=s.topk(50).indices
    torch.cuda.synchronize()
    if not info: ref=(x,y,s,top)
    row=dict(seconds=time.perf_counter()-start,max_delta=float((ref[2]-s).abs().max()),cos_min=float((x*ref[0]).sum(1).min()),top1_changed=int((top[:,0]!=ref[3][:,0]).sum()),overlap_50=float((top[:,:,None]==ref[3][:,None,:]).any(-1).float().mean()))
    print(impl,dtype,row)
    info[impl+str(dtype)]=row
    Path('precision.json').write_text(json.dumps(info,indent=2))
    del m

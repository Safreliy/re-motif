import sys, time, zipfile, json, itertools
sys.path.insert(0,r'D:\MosaicVIII\deps')
import torch
from transformers import AutoModel,AutoTokenizer
p='../bge-m3'
t=AutoTokenizer.from_pretrained(p,local_files_only=True)
m=AutoModel.from_pretrained(p,local_files_only=True,weights_only=True,dtype=torch.float16,attn_implementation='sdpa').cuda().eval()
z=zipfile.ZipFile('../fiqa.zip')
texts=[json.loads(x)['text'] for x in itertools.islice(z.open('fiqa/corpus.jsonl'),2048)]
print(torch.cuda.get_device_name(),m.config._attn_implementation)
with torch.inference_mode():
 for l in [96,256,512]:
  for b in [8,32,64,128]:
   try:
    batch=t(texts[:b],padding='max_length',max_length=l,truncation=True,return_tensors='pt').to('cuda')
    def run():
     return torch.nn.functional.normalize(m(**batch).last_hidden_state[:,0].float())
    v=run()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    for i in range(12): run()
    torch.cuda.synchronize()
    print(l,b,12*b/(time.perf_counter()-start),torch.cuda.max_memory_allocated(),v.norm(dim=1).mean().item())
   except torch.cuda.OutOfMemoryError: break

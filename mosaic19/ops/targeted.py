"""Early pilot using only requested embedding pages. No persistent extra shard."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib,json,subprocess,torch
from .early import raw,Store,BASE,get
from mosaic19.model19 import capture
from tokenizers import Tokenizer
name='model-00032-of-00033.safetensors'
path=raw(name)
rev='96ea0a8503cae69ab63ba4710bce595e50d2998e'
url='https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/resolve/'+rev+'/'+name
step=8*2**20
start=1017179672
end=2034298392
tok=Tokenizer.from_file('model/tokenizer.json')
pages=set()
for split,n in [('train',8),('calibration',4),('dev',4)]:
    for row in Path('data',split+'.jsonl').read_text().splitlines()[:n]:
        pages.update(i//2048 for i in tok.encode(json.loads(row)['text'],add_special_tokens=False).ids[:256])
trace=[]
def read(r):
    a,b=r
    if path.stat().st_size>=b:
        with path.open('rb') as f:
            f.seek(a)
            data=f.read(b-a)
    else:
        for _ in range(3):
            res=subprocess.run(['curl.exe','-fsL','--max-time','80','--range',f'{a}-{b-1}','-w','%{http_code}|%header{content-range}',url],stdout=subprocess.PIPE)
            suffix=f'206|bytes {a}-{b-1}/3983573400'.encode()
            if not res.returncode and res.stdout.endswith(suffix) and len(res.stdout)==b-a+len(suffix):
                data=res.stdout[:-len(suffix)]
                break
        else: raise IOError(r)
    assert len(data)==b-a
    trace.append([a,b,hashlib.sha256(data).hexdigest()])
    return torch.frombuffer(bytearray(data),dtype=torch.bfloat16).view(-1,2048)
class Rows:
    def __getitem__(self,ids):
        return torch.stack([cache[int(i)//2048][int(i)%2048] for i in ids.flatten()]).reshape(*ids.shape,2048)
with ThreadPoolExecutor(4) as pool:
    dense=pool.submit(read,(end,2078604824))
    cache=dict(zip(sorted(pages),pool.map(read,[(start+i*step,min(start+(i+1)*step,end)) for i in sorted(pages)])))
    dense=dense.result().flatten()
Path('summaries/targeted.json').write_text(json.dumps(sorted(trace)))
from .early import header
with path.open('rb') as f: h,offset=header(f)
def lookup(self,key):
    if key==BASE+'embed_tokens.weight': return Rows()
    if self.index[key]!=name: return get(self,key)
    r=h[key]
    a,b=[i+offset-end for i in r['data_offsets']]
    assert 0<=a<b<=dense.numel()*2 and r['dtype']=='BF16'
    return dense[a//2:b//2].reshape(r['shape'])
Store.get=lookup
capture.main()

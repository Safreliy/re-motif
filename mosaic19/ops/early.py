"""Bounded reads of completed ranges, even before shard completion."""
import json, os, hashlib
from pathlib import Path
import torch
from mosaic19.model19 import BASE, Store, dequant
from tokenizers import Tokenizer

def raw(name):
    p=Path("model")/name
    return p if p.exists() else Path(str(p)+".partial")

def header(f):
    n=int.from_bytes(f.read(8),"little")
    assert 0<n<100000000
    return json.loads(f.read(n)),8+n

def get(self,key):
    path=raw(self.index[key])
    with path.open("rb") as f:
        h,offset=header(f)
        r=h[key]
        a,b=r["data_offsets"]
        if b+offset>path.stat().st_size: raise EOFError((key,b+offset))
        f.seek(a+offset)
        data=bytearray(b-a)
        assert f.readinto(data)==len(data)
    dtype=dict(BF16=torch.bfloat16,F32=torch.float32,F8_E4M3=torch.float8_e4m3fn,I64=torch.int64)[r["dtype"]]
    return torch.frombuffer(data,dtype=dtype).reshape(r["shape"])

if __name__=="__main__":
    st=Store("model")
    for name in sorted(set(n for k,n in st.index.items() if k.startswith((BASE+"layers.0.",BASE+"embed_tokens.")))):
        path=raw(name)
        with path.open("rb") as f: h,offset=header(f)
        rows=[(offset+r["data_offsets"][1],k) for k,r in h.items() if k.startswith((BASE+"layers.0.",BASE+"embed_tokens."))]
        print(name,path.stat().st_size,max(rows),[r for r in rows if 'embed_tokens' in r[1]])
    print(os.getpid(),torch.cuda.get_device_name(),torch.__version__)
    for kind in ['gate','down','up']:
        key=BASE+'layers.0.mlp.experts.0.'+kind+'_proj.weight'
        try:
            w=get(st,key).cuda()
            s=get(st,key+'_scale_inv').cuda()
        except EOFError as e:
            print(e)
            continue
        y=dequant(w,s)
        ref=(w.float()*s.repeat_interleave(128,0).repeat_interleave(128,1)).bfloat16()
        assert torch.equal(y,ref) and torch.isfinite(y).all()
        print(kind,y.shape,y.float().square().mean().sqrt().item(),torch.cuda.max_memory_allocated())
    from mosaic19.model19.teacher import Teacher
    t=Teacher()
    print(t.config.hc_count)

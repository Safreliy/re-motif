"""Compare the complete initial source model to a fresh deterministic repeat."""
import torch,json,hashlib
from pathlib import Path

def read(name):
    p=Path(name+'.pt')
    r=json.loads(p.with_suffix('.json').read_bytes())
    assert hashlib.sha256(p.read_bytes()).hexdigest()==r['pt_sha']
    return r,torch.load(p,map_location='cpu',weights_only=True)['model']

def compare(s,inner):
    old,a=read(f'a00/{inner}{s}')
    new,b=read(f'ms{s:02}/{inner}{s}')
    assert old['loss']==new['loss']
    sa,sb=a.pop('state'),b.pop('state')
    assert sa.keys()==sb.keys() and all(torch.equal(sa[k],sb[k]) for k in sa)
    assert a.setdefault('versions',{})=={} and a==b
    return dict(seed=s,inner=inner,old=old['pt_sha'],new=new['pt_sha'],equal_tensors=len(sa),
                equal_meta=True,equal_loss=True)

if __name__=='__main__':
    print(json.dumps([compare(s,i) for s in range(3) for i in ('identity','silu')]))

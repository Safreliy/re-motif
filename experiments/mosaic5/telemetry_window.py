"""Check every branch against its original ST transfer and common step-120 state."""
from pathlib import Path
import json,sys
import numpy as np

def verify(root,stage):
    get=lambda p,n:json.loads((root/p/(n+'.json')).read_bytes())
    hist=lambda p,n:np.load(root/p/(n+'.npz'))['route_history']
    out=[]
    for j in json.loads((root/(stage+'.plan')).read_bytes())['jobs']:
        name=j['id']
        ref=name.replace('_'+j['window']+'_','_observe_')
        baseplan,traceplan=('a22','a26') if stage in ('a26','a27') else ('a21','a23')
        base=ref.replace('_observe_','_st_')
        a,b,c=get(baseplan,base),get(traceplan,ref),get(stage,name)
        assert a['logits_sha']==b['logits_sha'] and a['map_sha']==b['map_sha']
        assert b['window_sha']==c['window_sha']
        assert all(a[k]==b[k]==c[k] for k in ('sampled_sha','aug_sha','head_sha','source'))
        assert np.array_equal(hist(stage,name)[:40],hist(traceplan,ref)[:40])
        out.append((name,c['acc']-a['acc'],c['window']['modal_disagreement']))
    return out

if __name__=='__main__':
    result=verify(Path(sys.argv[1]),sys.argv[2])
    print(len(result),'jobs passed, mean delta vs ST and modal disagreement',np.array([x[1:] for x in result]).mean(0))

"""Synthetic invariants. Never reads measurement receipts."""
import base64,json,zlib
import numpy as np
import analyze as a

n=np.array([1,1000,20])
rows={}
for i in range(4):
    for j,arm in enumerate(a.arms):
        rows[i,arm] = {'terminal':(6.+i*.01+j*.02)*n,'best':(5.+i*.01)*n}
rows[5,'private'] = {'terminal':n,'best':n}
x=a.summarize(rows,n,1200,'terminal')
assert x['seeds']==list(range(4))
assert x['practical'] and np.isclose(x['ppl']['private'],np.exp(6.015))
for j,arm in enumerate(a.arms[1:],1):
    c=x['comparisons'][arm]
    assert c['p']==1/16 and c['p_holm']==1/8
    for v in c['bootstrap_pct'].values():
        assert np.allclose(v,100*(1-np.exp(-j*.02)))
x=a.summarize(rows,n,1200,'best')
assert not x['practical'] and x['comparisons']['scalar']['wins']==0
assert 'p' not in x['comparisons']['scalar']
raw=json.dumps({'hash':[[7,2,5,3.14]]}).encode()
s={'sealed':{'payload':base64.b64encode(zlib.compress(raw)).decode(),'sha':a.sha(raw)},
   'curve':[{'sha':'hash'}]*3,'best':0}
assert a.unpack(s,[{'id':7,'tokens':3}])[0]['terminal'][0]==3.14
s['sealed']['sha']='tampered'
try:
    a.unpack(s,[{'id':7,'tokens':3}])
except AssertionError:
    pass
else:
    raise ValueError('accepted tampered mask')
print('Synthetic paired resampling, aggregation, Holm, masking OK')

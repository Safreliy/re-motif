"""Compare routed dev run 330 with runs 268 and 308."""
from pathlib import Path
import json,hashlib
root=Path(__file__).resolve().parent/'sources/domain'
def get(name):return json.loads((root/name).read_bytes())
d=get('network_frozen_dev.json')
assert d['split']=='dev' and d['frozen_sha256']=='023a4d2cf0c5faf6992cf497e7da5f42e2e1d940464aa6e9a121d74e284ea19e' and d['sql_sha256']==get('sql_final_dev_check.json')['manifest']
for file,modes in [('../b7all/network_dp176.json',dict(teacher='teacher',t4='dp6',bank40='bank40',b7='b7')),('network_domain.json',dict(teacher='teacher',t4='t4',m8='m8'))]:
 ref=get(file)
 assert ref['tokenizer']==d['tokenizer']
 for a,b,n in [(d,ref,17),(d['prose'],ref['prose'],4)]:
  assert a['data']==b['data'] and len(a['rows'])==n
  for x,y in zip(a['rows'],b['rows'],strict=True):
   assert all(x[k]==y[k] for k in ('id','domain','token_sha256'))
   for i,j in modes.items():assert x['metrics'][i]==y['metrics'][j],(i,x['id'])
 if 'sql' in ref:
  for i,j in modes.items():
   old,new=ref['sql'][j],d['sql'][i]
   assert old==new
   assert len(new['rows'])==24 and all(x['pred']==y['pred'] and x['gold']==y['gold'] for x,y in zip(old['rows'],new['rows'],strict=True))
print('m8',d['sql']['m8']['correct'])

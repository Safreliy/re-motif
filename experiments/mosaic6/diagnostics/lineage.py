"""Check birth sites and persistence across independently decoded VI snapshots."""
from base64 import b64decode
from hashlib import sha256
import numpy as np

from .audit import require


def inspect_chain(records):
    prev=None
    seen=['source']
    for record in sorted(records,key=lambda r:r['position']):
        m=record['model']
        task=record['task']
        defs=m['defs']
        key=m['tasks'][task]['map']
        last=m['tasks'][seen[-1]]['map']
        seen.append(task)
        require(list(m['tasks'])==seen,'older maps missing or reordered')
        require(len(key)==len(last)==96,'unexpected route length')
        require(len(defs)<=64 and len(seen)<=24,'library capacity')
        require(len({(d['left'],d['right']) for d in defs[32:]})==len(defs)-32,
                'duplicate program')
        data=record['lineage']={}
        current=48
        raw=b64decode(m['state']['bank'],validate=True)
        bank=np.frombuffer(raw,dtype='<f4').astype(float)
        require(bank.shape==(16*4*4*9,),'wrong bank size')
        data['bank']=sha256(raw).hexdigest()
        if prev is not None:
            before=prev['model']
            require(before['seed']==m['seed'] and before['config']==m['config'],'incompatible neighbors')
            for old in before['tasks']:
                require(before['tasks'][old]==m['tasks'][old],'old task changed')
                for key_name in ('weight','bias'):
                    param='heads.'+old+'.'+key_name
                    require(m['state'][param]==before['state'][param],'old head changed')
            current=len(before['defs'])
            require(defs[:current]==before['defs'],'definition changed retroactively')
            origin=np.frombuffer(b64decode(before['state']['bank']),dtype='<f4').astype(float)
            data.update(previous=prev['model']['sha256'],
                        changed=int((origin!=bank).sum()),
                        drift=float(np.sqrt(np.mean((bank-origin)**2))))
        births=defs[current:]
        require(len(births)<=1,'too many births')
        spots=[i for i,(a,b) in enumerate(zip(last,key)) if a!=b]
        data.update(birth=None,spots=spots,inherited=sum(48<=q<current for q in key))
        if births:
            d=births[0]
            ancestor=d['parent']
            require(d['kind']=='Q' and d['born']==task and 32<=ancestor<current,'wrong birth')
            parent=defs[ancestor]
            require((d['left']==parent['left'])!=(d['right']==parent['right']),'wrong mutation')
            require(spots and spots==[i for i,q in enumerate(last) if q==ancestor][-2:]
                    and all(key[i]==current for i in spots),'wrong places')
            data['birth']=current
        else:
            require(not spots,'changed routes without birth')
        prev=record


def verify(records):
    for name,steps in [('NC',9),('LC',8),('NR',1),('LR',1)]:
        items=[r for r in records if r['method']==name]
        require(len(items)==steps,'unexpected chain length')
        inspect_chain(items)

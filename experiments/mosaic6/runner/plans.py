"""Build mirrored adaptation plans with reset caching."""
import json
from pathlib import Path
import protocol

def paired(name,src='a00',seeds=range(3),ks=(20,),inners=('identity','silu'),
           orders=range(2),phase='hold',recipes=None):
    jobs=[]
    for s in seeds:
        for k in ks:
            for inner in inners:
                for r,over in enumerate(recipes or [{}]):
                    config=dict(method='growth',inner=inner,seed=s,k=k,phase=phase,probe=40,
                                count=8,steps=[0,30,60,90,120],batch=64,strength=.02,
                                lr=.0003,freeze_bn=False,recipe=r)
                    config.update(over)
                    for order in [-1,*orders]:
                        chain=protocol.orders(phase!='test')[max(order,0)]
                        if phase=='test': chain=chain+['c10all']
                        parent=f'{src}/{inner}{s}'
                        for i,t in enumerate(chain):
                            label=f'{name}/{len(jobs):05}'
                            jobs.append(dict(config,name=label,parent=parent,task=t,order=order,
                                        mode='reset' if order<0 else 'cum',
                                        pos=1 if order<0 else i+1,history=[] if order<0 else chain[:i]))
                            if order>=0: parent=label
    Path(name+'.plan').write_text(json.dumps(dict(entry='trainer.py',jobs=jobs),indent=1))

if __name__=='__main__':
    paired('a01',recipes=[dict(strength=0),dict(strength=.02),dict(strength=.02,freeze_bn=True)])

def scratch(name,seeds=range(3),ks=(20,100),phase='hold'):
    seq=protocol.orders(phase!='test')[0]+(['c10all'] if phase=='test' else [])
    jobs=[]
    for s in seeds:
        for k in ks:
            for t in seq:
                jobs.append(dict(name=f'{name}/{len(jobs):05}',parent='',task=t,k=k,seed=s,
                    steps=[0,30,60,90,120,200,300,400],phase=phase,method='cnn',inner='cnn',
                    mode='reset',probe=0,batch=64,order=-1,pos=1,history=[],recipe=0))
    Path(name+'.plan').write_text(json.dumps(dict(entry='trainer.py',jobs=jobs),indent=1))

"""Small synthetic graph for browser regression testing only. No fitted results."""
import numpy as np
from .codec import encode


def fixture(inner='silu', seed=7, width=4, levels=3, group=2, skip=1., gain=1.):
    rng = np.random.default_rng(seed)
    cfg = dict(width=width, levels=levels, group=group, inner=inner, skip=skip, gain=gain,
               pool=2, limit=64)
    defs = [dict(kind='kernel',born='source') for _ in range(16)]
    defs += [dict(kind='P',left=i,right=(i+1)%16,born='source') for i in range(16)]
    defs += [dict(kind='Q',left=16+i,right=(3*i)%16,born='source') for i in range(16)]
    defs.append(dict(kind='Q',left=16,right=2,parent=32,born='c12'))
    tasks = {'c12':dict(classes=5,seed=7,map=[32]*(levels*width//group)),
             'c13':dict(classes=5,seed=11,map=[48 if i%3==0 else 32+i%2
                                               for i in range(levels*width//group)])}

    def rand(*shape):
        return rng.standard_normal(shape).astype('<f4')

    state = {'bank':rand(16,group,group,3,3)/np.float32(3*group**.5),
             'patch.0.weight':rand(width,3,2,2)*np.float32(.3)}

    def bn(key):
        state[key+'.weight'] = 1+rand(width)*.1
        state[key+'.bias'] = rand(width)*.1
        state[key+'.running_mean'] = rand(width)*.1
        state[key+'.running_var'] = .5+np.abs(rand(width))

    bn('patch.1')
    for i in range(levels):
        state[f'mix.{i}.0.weight'] = rand(width,width,1,1)/np.float32(width**.5)
        bn(f'mix.{i}.1')
    for task in tasks:
        state['heads.'+task+'.weight'] = rand(5,width*4)/np.float32((width*4)**.5)
        state['heads.'+task+'.bias'] = rand(5)*.1
    blob = encode(dict(state=state,seed=seed,config=cfg,tasks=tasks,defs=defs))
    image = rng.integers(0,256,(3,32,32),dtype='u1')
    return blob,image

"""Compact native encoding of the secondary III HL model, reversible to IV IR.

Version iii48 fixes four layers, fan-in geometry and aggregation. All *variable*
links, choices, child references, coefficients and class assignments are stored.
"""
from hashlib import sha256
import math
import numpy as np
if __package__:
    from . import codec
else:
    import codec


def offsets(level):
    return (1<<level,2 if level==0 else 1,13,25)


def expand(obj):
    bank=np.asarray(obj.pop("bank"))
    packed=obj.pop("defs")
    if bank.shape!=(16,2) or bank.dtype!=np.float32 or len(packed)!=64:
        raise ValueError("Bad III library")
    w=np.zeros((17,3),np.float32)
    w[:16,:2]=bank
    w[16,:2]=1/math.sqrt(2)
    defs=np.asarray([(x&15,x>>4) for x in packed],np.int64).reshape(32,2,2).tolist()
    lib=[dict(n=2,addr=d[stage],act=[act,act],gen=0)
         for stage,act in enumerate(("tanh","id")) for d in defs]
    lib.append(dict(n=2,addr=[16],act=["tanh"],gen=0))
    for i in range(32):
        lib.append(dict(n=2,nodes=[[i,[0,1]],[32+i,[2,3]]],out=[4,5],gen=1))
    code=obj.pop("bindings")
    if len(code)!=168:
        raise ValueError("Bad III bindings")
    bits=int.from_bytes(code,"little")
    nodes=[]
    for level in range(4):
        start=144*level
        inbound=[[] for _ in range(48)]
        for i in range(48):
            k,route=bits&31,(bits>>5)&3
            bits>>=7
            j=(i+offsets(level)[route])%48
            nodes.append([65+k,[start+i,start+j]])
            inbound[i].append(start+48+2*i)
            inbound[(i+(1<<level))%48].append(start+49+2*i)
        nodes.extend([64,ports] for ports in inbound)
    obj.update(kind="dag1",lib=lib,w=w,map=dict(n=48,nodes=nodes,out=list(range(576,624))))
    return obj


def native(model):
    """Validate full reconstructed IR equality, including any repeated ports."""
    w,lib,m=model["w"],model["lib"],model["map"]
    d=bytes(lib[k]["addr"][0]+16*lib[k]["addr"][1] for i in range(32) for k in (i,i+32))
    shared=codec.pack(dict(kind="iii48",input=model["input"],bank=np.asarray(w[:16,:2]),defs=d))
    codes=0
    for level in range(4):
        for i in range(48):
            t,ports=m["nodes"][96*level+i]
            if not 65<=t<97:
                raise ValueError("Bad III macro ID")
            route=offsets(level).index((ports[1]-144*level-i)%48)
            codes|=(t-65+32*route)<<(7*(level*48+i))
    task=codec.pack(dict(classes=model["classes"],library=sha256(shared).digest(),
                         head=model["head"],bindings=codes.to_bytes(168,"little")))
    obj=codec.unpack(shared,numpy=True)
    obj.update(codec.unpack(task,numpy=True))
    obj.pop("library")
    if codec.pack(expand(obj))!=codec.pack(model):
        raise ValueError("Not a lossless III conversion")
    return shared,task

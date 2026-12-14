"""Binary address-head packets, source-only design e75d7df and validation repeat aecae50."""
from io import BytesIO
from struct import Struct

import numpy as np

if __package__:
    from .export import addresses,read_ids,floats,fixed_head,predict,compile_graph
else:
    from export import addresses,read_ids,floats,fixed_head,predict,compile_graph

HEADER = Struct("<4s6H4B3f")
MODES = ("fp32","l0","ternary","fixed")


def layout(version):
    if version not in (1,2):
        raise ValueError("address head version")
    return (4,32) if version==1 else (8,8)


def budget(hl,mode,n,version=1):
    layers,macros = layout(version)
    shared = 256 + (1024 if hl or mode=="l0" else 0) + (16*macros if hl else 0)
    head = {"fp32":10400,"l0":1625,"ternary":650,"fixed":0}[mode]
    padding = -head%8
    body = 64*layers*(2+(macros-1).bit_length())
    private = 40 + (body if hl else 0) + head + padding
    return dict(shared=shared,private=private,head=head,padding=padding,total=shared+n*private)


def pack(hl,mode,bank,defs,rows,version=1):
    layers,macros = layout(version)
    n = len(rows)
    use_bank = hl or mode=="l0"
    w,l,c,k,m = 64,layers*hl,5,16*use_bank,macros*hl
    scale = .125 if mode in ("l0","ternary") else 1.
    buf = BytesIO()
    buf.write(HEADER.pack(b"AH3"+bytes([version]),w,l,c,k,m,n,int(hl),MODES.index(mode),0,0,127.5,-1.,scale))
    if use_bank:
        buf.write(floats(bank,(16,2)))
    if hl:
        buf.write(addresses(defs,(m,2,2),16))
    for row in rows:
        buf.write(addresses(row["classes"],(c,),256))
        if hl:
            buf.write(addresses(row["indices"],(l,w),m))
            buf.write(addresses(row["routes"],(l,w),4))
        if mode=="fp32":
            buf.write(floats(row["head"],(65,5)))
        elif mode in ("l0","ternary"):
            buf.write(addresses(row["codes"],(65,5),32 if mode=="l0" else 3))
    if buf.tell()*8 != budget(hl,mode,n,version)["total"]:
        raise ValueError("packet length")
    return buf.getvalue()


def unpack(payload):
    buf = BytesIO(payload)
    magic,w,l,c,k,m,n,hl,idx,pad,z,scale,offset,mult = HEADER.unpack(buf.read(32))
    version = magic[-1]
    layers,macros = layout(version)
    if magic[:3]!=b"AH3" or hl>1 or idx>=4 or n<1 or pad or z:
        raise ValueError("address head version")
    mode = MODES[idx]
    use_bank = hl or mode=="l0"
    if ((w,l,c,k,m)!=(64,layers*hl,5,16*use_bank,macros*hl) or (scale,offset)!=(127.5,-1.)
            or mult!=(.125 if mode in ("l0","ternary") else 1.)
            or len(payload)*8!=budget(hl,mode,n,version)["total"]):
        raise ValueError("incompatible header")

    def weights(count):
        a = np.frombuffer(buf.read(count*4),dtype="<f4")
        if not np.isfinite(a).all():
            raise ValueError("nonfinite weights")
        return a

    bank = weights(32).reshape(16,2) if use_bank else None
    defs = read_ids(buf,(m,2,2),16) if hl else None
    rows = []
    for _ in range(n):
        classes = read_ids(buf,(5,),256)
        if len(set(classes))!=5:
            raise ValueError("class IDs")
        row = dict(W=w,L=l,C=c,K=k,M=m,classes=classes,mode=mode,hier=bool(hl),free=False)
        if use_bank:
            row["bank"] = bank
        if hl:
            row.update(defs=defs,indices=read_ids(buf,(l,w),m),
                       routes=read_ids(buf,(l,w),4),route="learned")
        if mode=="fp32":
            head = weights(325).reshape(65,5)
        elif mode=="fixed":
            head = np.vstack((fixed_head(64,5),np.zeros(5,np.float32)))
        else:
            values = bank.ravel() if mode=="l0" else np.array([-1,0,1],np.float32)
            row["codes"] = read_ids(buf,(65,5),len(values))
            head = values[row["codes"]]*np.float32(mult)
        row.update(head=head[:-1],bias=head[-1])
        rows.append(row)
    assert not buf.read()
    return rows


def infer(row,x):
    if row["hier"]:
        return predict(compile_graph(row),x)
    return x @ row["head"] + row["bias"]

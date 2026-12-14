"""Optional NM3 extension. Pack symmetric Q2/Q4/Q8 tensors with explicit scales.

Model structure and the input transform are unchanged. These bytes represent
storage; prediction still runs after dequantization into float32.
"""
from io import BytesIO
import numpy as np
if __package__:
    from .export import HEADER, pack, unpack, floats, read_ids
    from .bits import count
else:
    from export import HEADER, pack, unpack, floats, read_ids
    from bits import count


def qcount(model, tasks=1, bank=8, head=8):
    if bank not in (2,4,8,32) or head not in (2,4,8,32):
        raise ValueError("Supported widths are 2, 4, 8 and 32 bits")
    if model.get("free") or (head!=32 and not model["train_head"]):
        raise ValueError("Requires a discrete library and an explicit quantized head")
    cost=count(model,tasks)
    detail=cost["detail"]
    if bank!=32:
        detail["shared"]["bank"]=32+2*model["K"]*bank
    if head!=32:
        detail["per_task"]["head"]=64+(model["W"]+1)*model["C"]*head
    for name,part in detail.items():
        part["padding"]=0
        part["padding"]=-sum(part.values())%8
        cost[name]=sum(part.values())
    cost["total"]=cost["shared"]+tasks*cost["per_task"]
    return cost


def quantize(x,b):
    a=np.asarray(x,dtype="<f4")
    limit=2**(b-1)-1
    scale=np.maximum(np.float32(1e-12),np.abs(a).max())/np.float32(limit)
    codes=np.clip(np.rint(a/scale),-limit,limit).astype(np.int32)+limit
    return scale,codes


def qpack(models,bank=8,head=8):
    """Replace only the parameter fields in the validated NM3 payload."""
    raw=pack(models)
    d=models[0]
    n=len(models)
    budget=qcount(d,n,bank,head)
    if bank==head==32:
        return raw
    # Integer mode code occupies the spare float32 field.
    header=HEADER.pack(*HEADER.unpack(raw[:32])[:-1],64*bank+head)
    src=BytesIO(raw[32:])
    out=BytesIO()
    out.write(header)
    layout=count(d)["detail"]
    def params(width,shapes):
        codes=[]
        for shape in shapes:
            chunk=src.read(4*int(np.prod(shape)))
            if width==32:
                out.write(chunk)
            else:
                scale,idx=quantize(np.frombuffer(chunk,"<f4"),width)
                out.write(floats(scale,()))
                codes.append(idx)
        return codes

    def append_bits(codes,width,*lengths):
        # The packed addresses follow immediately after codes, with a single
        # padding boundary per shared section or task.
        tail=np.concatenate([read_ids(src,(n,),2) for n in lengths if n] or [np.empty(0,dtype=int)])
        if codes:
            x=np.concatenate(codes)
            bits=((x[:,None]>>np.arange(width))&1).astype(np.uint8).ravel()
            tail=np.concatenate([bits,tail])
        out.write(np.packbits(tail,bitorder="little").tobytes())
    append_bits(params(bank,[(d["K"],2)]),bank,layout["shared"]["definitions"])
    for _ in models:
        out.write(src.read(d["C"]))
        shapes=[(d["W"],d["C"]),(d["C"],)] if d["train_head"] else []
        append_bits(params(head,shapes),head,layout["per_task"]["addresses"],layout["per_task"]["routes"])
    if src.read() or out.tell()*8!=budget["total"]:
        raise ValueError("Quantized size disagrees with budget")
    return out.getvalue()


def qunpack(payload):
    hdr=HEADER.unpack(payload[:32])
    mode=hdr[-1]
    if mode==0:
        return unpack(payload)
    _,w,l,c,k,m,n,r,h,f,train,*_=hdr
    bank,head=divmod(int(mode),64)
    if mode!=int(mode) or r>2:
        raise ValueError("Invalid mode")
    d=dict(W=w,L=l,C=c,K=k,M=m,route=("fixed","learned","random")[r],hier=h,free=f,train_head=train)
    if qcount(d,n,bank,head)["total"]!=len(payload)*8:
        raise ValueError("Quantized size mismatch")
    src=BytesIO(payload[32:])
    out=BytesIO()
    out.write(HEADER.pack(*hdr[:-1],0.))
    layout=count(d)["detail"]

    def restore(width,shapes,*lengths):
        steps=[]
        for size in shapes:
            if width==32:
                out.write(src.read(4*size))
            else:
                scale=np.frombuffer(src.read(4),"<f4")[0]
                if not np.isfinite(scale) or scale<=0:
                    raise ValueError("Invalid quantization scale")
                steps.append((size,scale))
        size=sum(lengths)+sum(s*width for s,_ in steps)
        bits=read_ids(src,(size,),2) if size else np.empty(0,dtype=int)
        for s,scale in steps:
            codes=bits[:s*width].reshape(s,width) @ (1<<np.arange(width))
            bits=bits[s*width:]
            if np.any(codes==2**width-1):
                raise ValueError("Reserved code")
            vals=(codes-(2**(width-1)-1)).astype("<f4")*scale
            out.write(floats(vals,(s,)))
        for n in lengths:
            out.write(np.packbits(bits[:n],bitorder="little").tobytes())
            bits=bits[n:]
    restore(bank,[2*k],layout["shared"]["definitions"])
    for _ in range(n):
        out.write(src.read(c))
        restore(head,[w*c,c] if train else [],layout["per_task"]["addresses"],layout["per_task"]["routes"])
    if src.read():
        raise ValueError("Unexpected trailing bytes")
    return unpack(out.getvalue())

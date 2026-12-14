"""Pack and verify the post-freeze paired direct-head control. See export-head-plan.md."""
import argparse
from base64 import b64decode
from hashlib import sha256
import gzip
import json
from pathlib import Path
import struct
import numpy as np
from export_quant import quantize

HEADER=struct.Struct("<4s6HI3f")
MAGIC=b"NMH\x01"
W,C=64,5


def size(n,b):
    if not 1<=n<=65535 or b not in (4,32):raise ValueError("NMH version or length")
    return 32+n*(1305 if b==32 else 176)


def header(n,b):
    return HEADER.pack(MAGIC,W,C,n,8,8,b,0,127.5,-1.,0.)


def pack(items,b):
    expected=size(len(items),b)
    payload=bytearray(header(len(items),b))
    for r in items:
        labels=np.asarray(r["class_ids"])
        if (labels.shape!=(C,) or labels.dtype.kind not in "iu" or len(set(labels))!=C
                or labels.min()<0 or labels.max()>255):
            raise ValueError("Class IDs")
        payload.extend(labels.astype("u1").tobytes())
        codes=[]
        for key,shape in [("head",(W,C)),("bias",(C,))]:
            a=np.asarray(r[key],dtype="<f4")
            if a.shape!=shape or not np.isfinite(a).all():raise ValueError(key)
            if b==32:payload.extend(a.tobytes())
            else:
                scale,v=quantize(a,b)
                payload.extend(struct.pack("<f",scale))
                codes.append(v.ravel().astype("u1"))
        if b==4:
            v=np.pad(np.concatenate(codes),(0,1))
            payload.extend((v[::2]|(v[1::2]<<4)).tobytes())
    if len(payload)!=expected:raise AssertionError("Invalid encoded length")
    return bytes(payload)


def unpack(raw):
    if len(raw)<32:raise ValueError("Truncated header")
    info=HEADER.unpack_from(raw)
    n,b=info[3],info[6]
    if size(n,b)!=len(raw) or header(n,b)!=raw[:32]:raise ValueError("Invalid header or length")
    offset=32
    def take(dtype,count):
        nonlocal offset
        a=np.frombuffer(raw,dtype,count,offset)
        offset+=a.nbytes
        return a
    result=[]
    for _ in range(n):
        labels=take("u1",C)
        if len(set(labels))!=C:raise ValueError("Duplicate classes")
        if b==32:
            params=take("<f4",325)
        else:
            scales=take("<f4",2)
            codes=take("u1",163)
            v=np.stack((codes&15,codes>>4),axis=1).ravel()
            if (v.max()>14 or v[-1]!=0 or not np.isfinite(scales).all()
                    or scales.min()<=0):raise ValueError("Invalid Q4 data")
            params=(v[:-1].astype("f4")-7)*np.repeat(scales,[320,5])
        if not np.isfinite(params).all():raise ValueError("Nonfinite")
        result.append(dict(class_ids=labels,head=params[:320].reshape(W,C),bias=params[320:]))
    return result


def key(r):
    return r["task"],r["seed"],r["rep"]


def unique(rows,fn):
    index={}
    for row in rows:
        k=fn(row)
        if k in index:raise ValueError("Duplicate "+str(k))
        index[k]=row
    return index


def run(data,operator,weights,damage,out):
    from export_replay import logs,load,idhash,image_input,classes
    from stats import interval
    head=unique((r for r in logs(operator/"controls") if r["method"]=="head"
                 and r["config"]["family"]=="control" and r["shot"]==20),key)
    hl=unique((r for r in logs(operator/"main") if r["method"]=="hl"
               and r["phase"]=="test" and r["shot"]==20),key)
    with gzip.open(weights,"rt") as f:models=unique(map(json.loads,f),lambda r:r["id"])
    with gzip.open(damage,"rt") as f:
        q4={r["id"]:r["quant"]["q4_head"] for r in map(json.loads,f)}
    dims=range(16,20),range(200,220),range(5)
    keys=[(t,s,r) for t in dims[0] for s in dims[1] for r in dims[2]]
    if set(head)!=set(keys) or set(hl)!=set(keys) or {r["id"] for r in head.values()}!=set(models):
        raise ValueError("Grid mismatch")
    inputs={}
    for t in dims[0]:
        x,y,idx=load(data,"cifar",t,"test")
        inputs[t]=image_input(x,W),y,idhash(idx),list(classes(data,"cifar",t))
    records=[]
    packs={4:[],32:[]}
    for k in keys:
        r,a=head[k],hl[k]
        m=models[r["id"]]
        x,y,digest,labels=inputs[k[0]]
        if not (r["freeze"] and a["freeze"] and r["phase"]=="test" and
                r["support"]["ids_hash"]==a["support"]["ids_hash"] and
                r["query"]["ids_hash"]==digest==a["query"]["ids_hash"]):
            raise ValueError("Unpaired or unfrozen")
        raw=b64decode(r["pred_b64"],validate=True)
        gpu=np.frombuffer(raw,dtype="u1")
        if sha256(raw).hexdigest()!=r["pred_hash"] or int((gpu==y).sum())!=r["correct"]:
            raise ValueError("Bad original predictions")
        record=dict(id=r["id"],n=len(y),gpu=r["correct"],repeat=m["pred_hash"]==r["pred_hash"],
                    hl=q4[a["id"]])
        for b in (32,4):
            item=dict(m,class_ids=labels)
            blob=pack([item],b)
            d=unpack(blob)[0]
            if b==32 and pack([d],b)!=blob:raise ValueError("Float roundtrip")
            if k[1:]==(200,0):packs[b].append(item)
            z=x@d["head"]+d["bias"]
            if z.dtype!=np.float32 or not np.isfinite(z).all():raise ArithmeticError("Logits")
            pred=z.argmax(1).astype("u1")
            record[str(b)]=dict(correct=int((pred==y).sum()),changed=int((pred!=gpu).sum()),
                                sha=sha256(pred).hexdigest(),payload=sha256(blob).hexdigest())
        records.append(record)
    shape=tuple(map(len,dims))
    def score(name):
        return np.array([100*(r[name]["correct"] if name in ("32","4") else r[name])/r["n"]
                         for r in records]).reshape(shape)
    values={name:score(name) for name in ("gpu","32","4","hl")}
    summary=dict(accuracy={name:float(v.mean()) for name,v in values.items()},
                 loss=interval(values["32"]-values["4"],2),
                 vs_hl=interval(values["4"]-values["hl"],2),
                 repeated=sum(r["repeat"] for r in records),n=sum(r["n"] for r in records),
                 different=sum(r["32"]["changed"] for r in records),
                 matches=sum(r["32"]["changed"]==0 for r in records),
                 weights=sha256(weights.read_bytes()).hexdigest(),bits={},packages={})
    out.mkdir(parents=True,exist_ok=True)
    for b,items in packs.items():
        blob=pack(items,b)
        if len(unpack(blob))!=4:raise ValueError("Invalid target count")
        name=f"linear-{b}.nmh"
        (out/name).write_bytes(blob)
        summary["packages"][name]=sha256(blob).hexdigest()
        summary["bits"][b]={n:size(n,b)*8 for n in (1,4,16,100)}
    for name,result in [("summary",summary),("records",records)]:
        (out/(name+".json")).write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print(summary["accuracy"],summary["repeated"],summary["different"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("data","operator","weights","damage","out"):p.add_argument(k,type=Path)
    p.add_argument("--official",action="store_true")
    args=p.parse_args()
    if not args.official:p.error("--official required for post-freeze replay")
    run(args.data,args.operator,args.weights,args.damage,args.out)

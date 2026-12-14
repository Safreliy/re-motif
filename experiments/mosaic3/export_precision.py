"""Full CIFAR-20 check of FP32 NM3 decoding, supplementary to the FP64 reference."""
from argparse import ArgumentParser
from base64 import b64decode
from hashlib import sha256
from pathlib import Path
import json
import gzip
import time
import numpy as np
if __package__:
    from .export_replay import maps,pack,unpack,classes,load,idhash,image_input
    from .export import compile_graph,predict
    from .export_quant import qpack,qunpack
else:
    from export_replay import maps,pack,unpack,classes,load,idhash,image_input
    from export import compile_graph,predict
    from export_quant import qpack,qunpack


def run(data,main,limit_seconds,damage):
    start=time.monotonic()
    with gzip.open(damage,"rt",encoding="utf8") as stream:
        reference={r["id"]:r["quant"]["q4_head"] for r in map(json.loads,stream)}
    cache={}
    for t in range(16,20):
        x,y,idx=load(data,"cifar",t,"test")
        cache[t]=(image_input(x,64),y,idx,classes(data,"cifar",t))
    index={}
    detail=[]
    methods=("ff","fl","hf","hl")
    summary={m:dict(maps=0,hash_matches=0,n=0,gpu_correct=0,cpu_correct=0,mismatches=0,q4_correct=0,q4_ref_correct=0,q4_different_counts=0) for m in methods}
    for row,model in maps(main,"main_cifar_??_2??_20_?_*.json"):
        if time.monotonic()-start>limit_seconds:raise TimeoutError("Replay time limit")
        t,k=row["task"],row["method"]
        coord=(t,row["seed"],row["rep"],k)
        if coord in index or row["id"]!=model["id"] or row["phase"]!="test" or not row["freeze"]:
            raise ValueError("Invalid cell")
        x,y,ids,labels=cache[t]
        gpu=np.frombuffer(b64decode(row["pred_b64"],validate=True),dtype=np.uint8)
        if (idhash(ids)!=row["query"]["ids_hash"] or sha256(gpu).hexdigest()!=row["pred_hash"]
                or row["correct"]!=int((gpu==y).sum())):
            raise ValueError("GPU row does not match query")
        payload=pack([dict(model,class_ids=list(labels))])
        d=unpack(payload)[0]
        if pack([d])!=payload:raise ValueError("Round-trip mismatch")
        q=qunpack(qpack([d],bank=32,head=4))[0]
        for field in ("bank","routes","indices")+(("defs",) if d["hier"] else ()):
            if not np.array_equal(q[field],d[field]):raise ValueError("Q4 modified graph")
        # Same graph. Decode once and evaluate both heads on the same activations.
        trace=[]
        scores=predict(compile_graph(d),x,trace)
        q4=trace[-1]["out"] @ q["head"] + q["bias"]
        del trace
        if scores.dtype!=np.float32 or not np.isfinite(scores).all():
            raise ValueError("Expected finite FP32 output")
        cpu=scores.argmax(1).astype(np.uint8)
        index[coord]=(sha256(payload).digest(),sha256(cpu).digest())
        diff=np.flatnonzero(cpu!=gpu)
        r=summary[k]
        r["maps"]+=1
        r["hash_matches"]+=int(sha256(cpu).hexdigest()==row["pred_hash"])
        r["n"]+=len(y)
        r["gpu_correct"]+=row["correct"]
        r["cpu_correct"]+=int((cpu==y).sum())
        r["mismatches"]+=len(diff)
        q4_correct=int((q4.argmax(1)==y).sum())
        r["q4_correct"]+=q4_correct
        r["q4_ref_correct"]+=reference[row["id"]]
        r["q4_different_counts"]+=int(q4_correct!=reference[row["id"]])
        for j in diff:
            detail.append(dict(model=row["id"],id=int(ids[j]),target=int(y[j]),
                               gpu=int(gpu[j]),cpu=int(cpu[j]),scores=scores[j].tolist()))
        if len(index)%100==0:print(len(index),len(detail),"differences",flush=True)
    expected={(t,s,r,k) for t in range(16,20) for s in range(200,220) for r in range(5) for k in methods}
    if set(index)!=expected:raise ValueError("Incomplete main grid")
    def fingerprint(column):
        return sha256(b"".join(index[k][column] for k in sorted(index))).hexdigest()
    return dict(numpy=np.__version__,by_method=summary,differences=sorted(detail,key=lambda r:(r["model"],r["id"])),
                models_sha256=fingerprint(0),answers_sha256=fingerprint(1))


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    for field in ("data","main","out"):
        parser.add_argument(field,type=Path)
    parser.add_argument("--damage",type=Path,required=True)
    parser.add_argument("--official",action="store_true")
    parser.add_argument("--seconds",type=int,default=1800)
    o=parser.parse_args()
    if not o.official:parser.error("Use --official after the freeze")
    result=run(o.data,o.main,o.seconds,o.damage)
    o.out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")

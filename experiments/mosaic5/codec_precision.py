"""Preregistered validation-only precision and fixed-map sensitivity check."""
import argparse
import json
from pathlib import Path
import struct
import zipfile
from codec_archive import read_map

import numpy as np
import torch

import codec as c
import data
from model import Mosaic


def quantize(t, bits):
    v=t.numpy()
    if bits==32:
        return v.astype("<f4").tobytes()
    if bits==16:
        return v.astype("<f2").tobytes()
    if bits==8:
        scale=np.float32(float(np.abs(v).max())/127 or 1.)
        return struct.pack("<f",scale)+np.clip(np.rint(v/scale),-127,127).astype("i1").tobytes()
    raise ValueError(bits)


def pack(m, bank_bits, head_bits):
    bank, task=c.encode(m)
    n=len(c.floats(m.bank))
    a=bytes([bank_bits])+bank[:-n]+b"".join(quantize(t,bank_bits) for t in c.tensors(m.bank))
    n=len(c.floats(m.head))
    b=(bytes([head_bits])+c.TASK.pack(b"MT51",m.head.out_features,c.digest(a))
       +task[c.TASK.size:-n]+b"".join(quantize(t,head_bits) for t in c.tensors(m.head)))
    return a,b


def expand(raw,module):
    bits=raw[0]
    out=[]
    pos=len(raw)
    for t in reversed(list(c.tensors(module))):
        size=t.numel()*bits//8
        pos-=size
        values=np.frombuffer(raw[pos:pos+size],dtype={8:"i1",16:"<f2",32:"<f4"}[bits]).astype("<f4")
        if bits==8:
            pos-=4
            values*=struct.unpack_from("<f",raw,pos)[0]
        out.append(values.tobytes())
    return raw[1:pos]+b"".join(reversed(out))


def unpack(a,b):
    magic,w,flags,n=c.BANK.unpack_from(a,1)
    tm,classes,digest=c.TASK.unpack_from(b,1)
    c.check(digest==c.digest(a) and magic==b"MB51" and tm==b"MT51")
    m=Mosaic(width=w,classes=classes)
    bank=expand(a,m.bank)
    task=c.TASK.pack(tm,classes,c.digest(bank))+expand(b,m.head)[c.TASK.size:]
    return c.decode(bank,task)


def evaluate_model(m,x):
    return torch.cat([m(z) for z in x.split(128)]).numpy()


@torch.no_grad()
def measure(args):
    torch.set_num_threads(2)
    torch.manual_seed(34)
    train=data.read(args.c100,"c100")[0]["train"]
    tasks=json.loads(args.splits.read_bytes())["tasks"]
    archived={}
    if args.archive:
        with zipfile.ZipFile(args.archive) as z:
            for entry in json.loads(z.read("index.json")):
                archived[entry["meta"]["pt_sha"]]=read_map(z,entry)
    rows=[]
    pred={}
    for task in ("c10","c11"):
        ids=np.concatenate(tasks[task]["hold"])
        x=(torch.from_numpy(train[ids]).float()-127.5)/127.5
        for bank in range(3):
            for support in range(3):
                pair=None
                for method in ("static","frequency"):
                    tag=f"{method}_{task}_100_{bank}_{support}"
                    path=args.raw/tag
                    meta=json.loads(path.with_suffix(".json").read_text())
                    assert meta["split"]=="validation"
                    for ext in (("npz",) if args.archive else ("npz","pt")):
                        assert c.hashlib.sha256(path.with_suffix("."+ext).read_bytes()).hexdigest()==meta[ext+"_sha"]
                    d=np.load(path.with_suffix(".npz"))
                    if pair is None:
                        pair=d
                    for k in ("example_id","y","support_id"):
                        np.testing.assert_array_equal(d[k],pair[k])
                    np.testing.assert_array_equal(ids,d["example_id"])
                    m=c.decode(*archived[meta["pt_sha"]]) if args.archive else c.from_checkpoint(path.with_suffix(".pt"))
                    original=c.encode(m)
                    baseline=None
                    for group,k in (("original",32),("bank",16),("all",16),("bank",8),("all",8),("noise",32)):
                        if group in ("original","noise"):
                            a,b=original
                            model=c.decode(a,b)
                            if group=="noise":
                                gen=torch.Generator().manual_seed(6131+bank)
                                noise=torch.empty(model.bank.mix.shape,dtype=torch.float32).uniform_(-1e-6,1e-6,generator=gen)
                                model.bank.mix.add_(noise)
                        else:
                            a,b=pack(m,k,k if group=="all" else 32)
                            model=unpack(a,b)
                        assert m.hard_map()==model.hard_map()
                        logits=evaluate_model(model,x)
                        assert np.isfinite(logits).all()
                        y=logits.argmax(1)
                        if group=="original":
                            baseline=y
                            base_logits=logits
                        key=group+str(k)
                        pred[tag+"_"+key]=y.astype("u1")
                        row=dict(task=task,method=method,bank=bank,support=support,mode=key,
                            n=len(y),correct=int((y==d["y"]).sum()),changed=int((y!=baseline).sum()),
                            rtx_changes=int((y!=d["pred"]).sum()),
                            max_abs=float(np.abs(logits-base_logits).max()),
                            shared=len(a)*8,private=len(b)*8,
                            head_bits=sum(t.numel() for t in c.tensors(m.head))*(k if group=="all" else 32),
                            shared_scales=32*len(list(c.tensors(m.bank))) if k==8 else 0,
                            private_scales=64 if k==8 and group=="all" else 0,
                            bank_sha=c.hashlib.sha256(a).hexdigest())
                        rows.append(row)
            print(task,bank,flush=True)
    return rows,pred


def summary(rows):
    result={}
    for key in dict.fromkeys(r["mode"] for r in rows):
        cell={}
        for method in ("static","frequency"):
            block=[r for r in rows if r["method"]==method and r["mode"]==key]
            assert len(block)==18 and len({r["bank_sha"] for r in block})==3
            def acc(data):
                return 100*sum(r["correct"] for r in data)/sum(r["n"] for r in data)
            a=dict(n=sum(r["n"] for r in block),correct=sum(r["correct"] for r in block),
                   changed=sum(r["changed"] for r in block),acc=acc(block),
                   by_task={t:acc([r for r in block if r["task"]==t]) for t in ("c10","c11")},
                   bits={str(n):float(np.mean([r["shared"]/n+r["private"] for r in block])) for n in (1,16,100)})
            orig=result.get("original32",{}).get(method,a)
            a["vs_fp32_pp"]=a["acc"]-orig["acc"]
            a["saving16_pct"]=100*(1-a["bits"]["16"]/orig["bits"]["16"])
            cell[method]=a
        cell["growth_pp"]=cell["frequency"]["acc"]-cell["static"]["acc"]
        cell["growth_saving16_pct"]=100*(1-cell["frequency"]["bits"]["16"]/cell["static"]["bits"]["16"])
        result[key]=cell
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("raw",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--c100",type=Path,required=True)
    p.add_argument("--splits",type=Path,default=Path("docs/mosaic5/splits.json"))
    p.add_argument("--archive",type=Path)
    args=p.parse_args()
    measurements,preds=measure(args)
    report=dict(torch=str(torch.__version__),summary=summary(measurements),rows=measurements)
    args.output.write_text(json.dumps(report,indent=2)+"\n")
    np.savez_compressed(args.output.with_suffix(".npz"),**preds)

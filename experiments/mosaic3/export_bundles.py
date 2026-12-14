"""Release compact real models from the first predeclared bank and support, with exact provenance."""
from argparse import ArgumentParser
from base64 import b64decode
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import json
import numpy as np
if __package__:
    from .export_replay import maps,pack,unpack,classes,reproduce,count
    from .export import compile_graph,predict
    from .export_quant import qpack,qunpack,qcount
else:
    from export_replay import maps,pack,unpack,classes,reproduce,count
    from export import compile_graph,predict
    from export_quant import qpack,qunpack,qcount


def collect(root):
    groups=defaultdict(list)
    for folder in ("main","domains"):
        for r,m in maps(root/folder):
            if r["seed"]!=200 or r["rep"]!=0:continue
            source=r["config"].get("pretrain",False)
            if source:
                if folder!="main" or r["method"]!="hl":continue
            elif r["shot"]!=(20 if folder=="main" else 50):continue
            if r["phase"]!=("source" if source else "test") or not r["freeze"]:
                raise ValueError("Expected frozen queue")
            groups[r["dataset"]+"-"+r["method"]].append((r,m))
    for name,data in groups.items():
        expected=([*range(12),16,17,18,19] if name=="cifar-hl" else
                  [16,17,18,19] if name.startswith("cifar") else [-1])
        data.sort(key=lambda pair:pair[0]["task"])
        if [r["task"] for r,_ in data]!=expected:
            raise ValueError("Wrong bundle membership: "+name)
    if len(groups)!=(12 if (root/"domains"/"models.jsonl.gz").exists() else 4):
        raise ValueError("Missing exported groups")
    return groups


def emit(output,key,blob,cost):
    if len(blob)*8!=cost["total"]:raise ValueError("Budget mismatch")
    path=output/(key+".nm3")
    path.write_bytes(blob)
    return dict(path=path.name,sha256=sha256(blob).hexdigest(),bytes=len(blob),bits=cost)


def bundle(data,output,name,pairs):
    models=[]
    for r,m in pairs:
        models.append(dict(m,class_ids=list(classes(data,r["dataset"],max(0,r["task"])))))
    raw=pack(models)
    decoded=unpack(raw)
    if pack(decoded)!=raw:raise ValueError("Binary roundtrip failed")
    info=emit(output,name,raw,count(models[0],len(models)))
    info["tasks"]=[]
    qmodels={}
    if name=="cifar-hl":
        info["quantized"]={}
        for n in (2,4,8):
            q=qpack(models,n,n)
            info["quantized"][n]=emit(output,name+"-q"+str(n),q,qcount(models[0],len(models),n,n))
            qmodels[n]=qunpack(q)
    if name.startswith("cifar-"):
        blob=qpack(models,32,4)
        info["q4_head"]=emit(output,name+"-q4-head",blob,qcount(models[0],len(models),32,4))
        qmodels["q4_head"]=qunpack(blob)
    for i,((r,m),d) in enumerate(zip(pairs,decoded,strict=True)):
        audit,(_,y,ids,x,scores)=reproduce(data,r,d,m,official=True)
        audit.update(map=i,classes=d["class_ids"].tolist(),query=r["query"]["ids_hash"],
                     gpu_correct=r["correct"],phase=r["phase"],task=r["task"])
        if r.get("pred_b64"):
            reference=np.frombuffer(b64decode(r["pred_b64"],validate=True),np.uint8)
            diff=reference!=scores.argmax(1)
            audit["mismatched_query_ids"]=ids[diff].tolist()
        if qmodels:
            audit["quantized"]={}
            for n,q in qmodels.items():
                values=predict(compile_graph(q[i]),x)
                entry=dict(correct=int((values.argmax(1)==y).sum()))
                if n==8 and "q8_correct" in r["stats"]:
                    entry["gpu_correct"]=r["stats"]["q8_correct"][r["config"]["tasks"].index(r["task"])]
                audit["quantized"][n]=entry
        info["tasks"].append(audit)
    return info


def main():
    parser=ArgumentParser(description=__doc__)
    for arg in ("data","operator","output"):
        parser.add_argument(arg,type=Path)
    parser.add_argument("--official",action="store_true")
    args=parser.parse_args()
    if not args.official:parser.error("Official replay is allowed only after the freeze")
    groups=collect(args.operator)
    args.output.mkdir(parents=True,exist_ok=True)
    results={}
    for key,pairs in sorted(groups.items()):
        results[key]=bundle(args.data,args.output,key,pairs)
        rows=results[key]["tasks"]
        print(key,len(rows),sum(r["match_hash"] for r in rows),"identical hashes",results[key]["bytes"],"B",flush=True)
    (args.output/"manifest.json").write_text(json.dumps(results,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    main()

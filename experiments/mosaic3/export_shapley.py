"""All 256 coalitions of eight L2 IDs, fixed maps. See export-shapley-plan.md."""
from argparse import ArgumentParser
from hashlib import sha256
from math import comb
from pathlib import Path
import json
import time
import numpy as np
if __package__:
    from .damage import Static
    from .export_replay import maps,pack,unpack,load,idhash,image_input
else:
    from damage import Static
    from export_replay import maps,pack,unpack,load,idhash,image_input


def attribution(scores):
    """Index of a score is an integer bit mask. ID 0 uses the low-order bit."""
    m=len(scores).bit_length()-1
    if len(scores)!=1<<m or not 1<=m<=16:
        raise ValueError("Expected a power of two, between 2 and 65536")
    result=[]
    for i in range(m):
        changes=[(scores[s|(1<<i)]-scores[s])/(m*comb(m-1,s.bit_count()))
                 for s in range(1<<m) if not s&(1<<i)]
        result.append(float(sum(changes)))
    if abs(sum(result)-scores[-1]+scores[0])>1e-8:
        raise ArithmeticError("Contributions do not recover the endpoint difference")
    return result


def coalitions(static,ids,types,y):
    """Turn off contributions at stage B. Leave every other coefficient unchanged."""
    if types>12:raise ValueError("Exhaustive evaluation restricted to small dictionaries")
    full=static.weights.copy()
    counts=[]
    for mask in range(1<<types):
        use=(mask>>ids)&1
        static.weights[:,:,1]=full[:,:,1]*use[:,:,None,None]
        pred=static().argmax(1)
        counts.append(int((pred==y).sum()))
    np.testing.assert_array_equal(static.weights,full)
    scores=[100*n/len(y) for n in counts]
    return dict(correct=counts,full_pred_hash=sha256(pred.astype("u1").tobytes()).hexdigest(),
                shapley=attribution(scores),count=np.bincount(ids.ravel(),minlength=types).tolist(),
                leave_one_out=[scores[-1]-scores[-1-(1<<i)] for i in range(types)])


def run(root,folder,so):
    selected={}
    for row,model in maps(folder,"main_cifar_hl_200_*.json"):
        if row["shot"] not in (None,20) or row["rep"]!=0:continue
        task=row["task"]
        if task in selected or row["id"]!=model["id"] or model["M"]!=8:
            raise ValueError("Unexpected records")
        selected[task]=(row,model)
    if set(selected)!=set(range(12))|set(range(16,20)):
        raise ValueError("Expected 12 source and 4 target maps")
    payload=pack([selected[t][1] for t in sorted(selected)])
    decoded=unpack(payload)
    results={}
    for task,model in zip(sorted(selected),decoded):
        row=selected[task][0]
        source=task<12
        if not (row["config"].get("pretrain",False)==source and
                row["phase"]==("source" if source else "test") and row["freeze"]):
            raise ValueError("Frozen main queue required")
        raw,y,ids=load(root,"cifar",task,"val" if source else "test")
        if idhash(ids)!=row["query"]["ids_hash"]:raise ValueError("Query mismatch")
        static=Static(so,model,image_input(raw,model["W"]))
        d=coalitions(static,model["indices"],model["M"],y)
        results[task]=dict(id=row["id"],source=source,n=len(y),gpu_correct=row["correct"],
                           hash_matches=d["full_pred_hash"]==row["pred_hash"],**d)
    return dict(defs=decoded[0]["defs"].tolist(),tasks=results)


if __name__=="__main__":
    a=ArgumentParser(description=__doc__)
    for name in ("data","folder","so","out"):
        a.add_argument(name,type=Path)
    a.add_argument("--official",action="store_true")
    opts=a.parse_args()
    if not opts.official:a.error("Use --official after the test freeze")
    t=time.perf_counter()
    result=run(opts.data,opts.folder,opts.so)
    opts.out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print("hash matches",sum(r["hash_matches"] for r in result["tasks"].values()),"/ 16")
    print("elapsed",time.perf_counter()-t)

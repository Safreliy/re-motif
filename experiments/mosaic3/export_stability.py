"""All 8-type coalitions, with a separate checkpoint per frozen map."""
import argparse
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from time import monotonic
import numpy as np
from export_shapley import Static,coalitions,attribution
from export_replay import maps,pack,unpack,load,idhash,image_input,classes
from stats import interval


def save(path,record):
    tmp=path.with_suffix(".part")
    tmp.write_text(json.dumps(record,allow_nan=False,separators=(",",":"))+"\n",encoding="utf8")
    tmp.replace(path)


def compare(a,b):
    a,b=np.array(a,float),np.array(b,float)
    ma,mb=a==a.max(),b==b.max()
    a-=a.mean()
    b-=b.mean()
    den=np.linalg.norm(a)*np.linalg.norm(b)
    return [float(a@b/den) if den else 0.,float(100*(ma&mb).sum()/ma.sum()/mb.sum())]


def bank_summary(batch):
    types=("shapley","count")
    out={}
    if len(set(d["library"] for d in batch))!=1:raise ValueError("Different libraries")
    if sorted((d["task"],d["rep"]) for d in batch)!=[(t,r) for t in range(16,20) for r in range(5)]:
        raise ValueError("Incomplete grid")
    p=[(a,b) for a,b in combinations(batch,2) if a["rep"]!=b["rep"]]
    if len(p)!=160:raise AssertionError("Pair count")
    def put(tag,values):
        out[tag+"_correlation"],out[tag+"_same_top"]=map(float,np.mean(values,axis=0))
    for metric in types:
        for same in (True,False):
            pairs=[compare(a[metric],b[metric]) for a,b in p if (a["task"]==b["task"])==same]
            if len(pairs)!=(40 if same else 120):raise ValueError("Invalid pair set")
            put(metric+("_within" if same else "_between"),pairs)
        for field in ("correlation","same_top"):
            out[metric+"_gap_"+field]=out[metric+"_within_"+field]-out[metric+"_between_"+field]
    put("frequency_value",[compare(d["count"],d["shapley"]) for d in batch])
    sh=np.array([d["shapley"] for d in batch])
    ct=np.array([d["count"] for d in batch])
    leaders=ct==ct.max(1,keepdims=True)
    out.update(positive=float((sh>0).sum(1).mean()),strongest=float(sh.max(1).mean()),
               most_frequent=float(((leaders*sh).sum(1)/leaders.sum(1)).mean()))
    return out


def summarize(rows):
    banks={s:bank_summary([d for d in rows if d["seed"]==s]) for s in range(200,220)}
    def report(start):
        def estimate(metric):
            v=np.array([b[metric] for seed,b in banks.items() if seed>=start])
            d=interval(v[None,:,None])
            return {k:d[k] for k in ("mean","lo","hi")}
        return {k:estimate(k) for k in banks[200]}
    flat={k:sum(max(d[k])==min(d[k]) for d in rows) for k in ("count","shapley")}
    return dict(banks=banks,all=report(200),without_first=report(201),flat=flat,
                maps=len(rows),match=sum(d["hash_matches"] for d in rows),
                predictions=sum(d["n"]*256 for d in rows),seconds=sum(d["seconds"] for d in rows))


def library(d):
    return sha256(np.asarray(d["bank"],"<f4").tobytes()+np.asarray(d["defs"],"u1").tobytes()).hexdigest()


def evaluate(args):
    started=monotonic()
    source=args.operator/("direct" if args.direct else "main")
    args.out.mkdir(parents=True,exist_ok=True)
    code=sha256()
    for path in [Path(__file__),Path(__file__).with_name("export_shapley.py"),args.so]:
        code.update(path.read_bytes())
    cache={}
    rows=[]
    for row,m in maps(source,"*.json" if args.direct else "main_cifar_hl_2??_20_?_*.json"):
        if row["method"]!="hl":continue
        if args.direct and (row["seed"]!=200 or row["rep"]!=0):continue
        if row["phase"]!="test" or not row["freeze"] or m["M"]!=8:
            raise ValueError("Invalid map")
        task=row["task"]
        ds=row["dataset"]
        payload=pack([dict(m,class_ids=list(classes(args.data,ds,max(task,0))))])
        d=unpack(payload)[0]
        sig=dict(id=row["id"],seed=row["seed"],rep=row["rep"],task=task,dataset=ds,W=m["W"],L=m["L"],
                 library=library(d),weights=sha256(payload).hexdigest(),query=row["query"]["ids_hash"],
                 pred=row["pred_hash"],code=code.hexdigest(),n=row["n"])
        path=args.out/(row["id"]+".json")
        if path.is_file():
            result=json.loads(path.read_bytes())
            if any(result.get(k)!=v for k,v in sig.items()):raise ValueError("Changed input "+row["id"])
        else:
            if monotonic()>=started+args.seconds:raise TimeoutError("Resume with the same arguments")
            t=monotonic()
            key=ds,task,m["W"]
            if key not in cache:
                x,y,ids=load(args.data,ds,max(task,0),"test")
                cache[key]=(image_input(x,m["W"]),y,idhash(ids))
            x,y,h=cache[key]
            if h!=sig["query"] or len(y)!=sig["n"]:raise ValueError("Query differs")
            stats=coalitions(Static(args.so,d,x),d["indices"],8,y)
            result=dict(**sig,**stats,seconds=monotonic()-t,hash_matches=stats["full_pred_hash"]==sig["pred"])
            save(path,result)
            if args.direct or (len(rows)+1)%10==0:
                print(len(rows)+1,row["id"],round(monotonic()-started,1),"s",flush=True)
        v=attribution([100*a/result["n"] for a in result["correct"]])
        np.testing.assert_allclose(v,result["shapley"],rtol=0,atol=1e-10)
        rows.append(result)
    rows.sort(key=lambda r:r["id"])
    if args.direct:
        base=json.loads(args.direct.read_bytes())
        source=[r for r in base if r["seed"]==200 and r["rep"]==0]
        if len(source)!=4 or len(set(d["library"] for d in rows+source))!=1:raise ValueError("Library mismatch")
        if not rows:raise ValueError("No direct maps")
        for d in rows:
            ref=[z["shapley"] for z in source if d["dataset"]!="cifar" or d["task"]==z["task"]]
            d["correlation"],d["same_top"]=compare(d["shapley"],np.mean(ref,axis=0))
    else:
        if len(rows)!=400:raise ValueError("Incomplete main")
        save(args.out/"summary.json",summarize(rows))
    save(args.out/"records.json",rows)
    print("Done",len(rows),sum(d["hash_matches"] for d in rows),"identical hashes",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("data","operator","so","out"):p.add_argument(name,type=Path)
    p.add_argument("--direct",type=Path,help="Use direct instead of main, compare to main records.json")
    p.add_argument("--seconds",type=int,default=2300)
    p.add_argument("--official",action="store_true")
    a=p.parse_args()
    if not a.official:p.error("--official required for frozen test data")
    evaluate(a)

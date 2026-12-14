"""Validation-only overlap intervention. See docs/mosaic3/export-disjoint-plan.md."""
import argparse
from base64 import b64encode,b64decode
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import time
import numpy as np
import data
from export_routes import difference
from stats import interval

TASKS=(12,13,14,15)
MODES=("ordinary","disjoint","half")


def supports(root):
    x,y,_=data.raw(root,"cifar",False)
    samplers={k:[] for k in MODES}
    pixels=lambda ids:{sha256(x[i]).digest() for i in ids}
    all_ids={r:{t:data.ids_for(root,"cifar",t,"train",20,r) for t in TASKS} for r in range(3)}
    forbidden=set().union(*(pixels(data.ids_for(root,"cifar",t,"val")) for t in TASKS))
    forbidden.update(*(pixels(ids) for choice in all_ids.values() for ids in choice.values()))
    for t in TASKS:
        g=np.random.default_rng([9047,t])
        ordinary=[all_ids[r][t] for r in range(3)]
        pool=data.ids_for(root,"cifar",t,"train")
        pools={c:iter(g.permutation(pool[y[pool]==c])) for c in data.classes(root,"cifar",t)}
        disjoint=[]
        seen=set()
        for ids in ordinary:
            fresh=[]
            for idx in ids:
                digest=sha256(x[idx]).digest()
                if digest in seen:
                    idx=next(i for i in pools[y[idx]] if sha256(x[i]).digest() not in forbidden)
                    digest=sha256(x[idx]).digest()
                    forbidden.add(digest)
                seen.add(digest)
                fresh.append(idx)
            disjoint.append(np.sort(fresh))
        if not np.array_equal(ordinary[0],disjoint[0]):raise ValueError("Anchor mismatch")
        def half(ids):
            return np.concatenate([g.permutation(ids[y[ids]==c])[:10] for c in pools])
        common=half(disjoint[0])
        overlap=[disjoint[0]]+[np.sort(np.concatenate([common,half(s)])) for s in disjoint[1:]]
        for mode,ids in zip(MODES,[ordinary,disjoint,overlap]):
            samplers[mode].append(ids)
    summary={}
    for mode,values in samplers.items():
        positions=samplers[mode]=np.array(values)
        by_task=[]
        shared=[]
        for task,v in zip(TASKS,positions):
            keys=[pixels(ids) for ids in v]
            if any(len(u)!=100 for u in keys):
                raise ValueError("Within-support duplicates")
            for ids in v:
                if not np.all(np.unique(y[ids],return_counts=True)[1]==20):raise ValueError("Balance")
            by_task.append(set.union(*keys))
            shared.append([len(a&b) for a,b in combinations(keys,2)])
        if any(a&b for a,b in combinations(by_task,2)):raise ValueError("Across-task overlap")
        if mode!="ordinary" and not np.all(np.asarray(shared)==(50 if mode=="half" else 0)):
            raise ValueError("Unexpected intersection")
        summary[mode]=dict(shared=shared,ids=[[data.idhash(ids) for ids in v] for v in positions])
    return samplers,summary


def features(root,samplers):
    import torch
    from controls import pixels
    x,y,_=data.raw(root,"cifar",False)
    result={}
    for key,values in samplers.items():
        result[key]=[]
        for batch in values.transpose(1,0,2):
            t,n=batch.shape
            a=pixels(torch.from_numpy(x[batch.reshape(-1)]),64).reshape(t,n,64)
            b=torch.tensor(np.asarray([np.searchsorted(data.classes(root,"cifar",task),y[ids])
                                       for task,ids in zip(TASKS,batch)]),dtype=torch.long)
            result[key].append((a,b))
    return result


def fit(seed,method,operator,x,y,deadline):
    import torch
    from train import defaults,make,groups
    cfg=defaults(seed=seed,dataset="cifar",L=8,M=8,common_init=True,method=method,
                 source=f"main_cifar_{method}_{seed}")
    net=make(cfg,operator/"main"/"logs")
    initial=sha256()
    for name in ("addr_logits","route_logits","head","bias"):
        param=getattr(net,name).detach()
        if not torch.equal(param[0].expand_as(param),param):raise ValueError("Task starts differ")
        initial.update(param[0].numpy().tobytes())
    lib=net.library()
    opt=torch.optim.Adam(groups(net,cfg))
    for step in range(200):
        if step%20==0 and time.monotonic()>deadline:raise TimeoutError("Time budget")
        opt.zero_grad(set_to_none=True)
        z=net(x,tau=.25**(step/199))
        loss=torch.nn.functional.cross_entropy(z.flatten(0,1),y.flatten())*4
        loss.backward()
        opt.step()
    if not torch.isfinite(loss):raise ArithmeticError("Nonfinite")
    if any(not torch.equal(lib[k],v) for k,v in net.library().items() if v is not None):
        raise ValueError("Library changed")
    routes=net.route_logits.detach().argmax(-1).numpy().astype("u1")
    return initial.hexdigest(),routes


def summarize(records):
    out={}
    for method in ("fl","hl"):
        results=[r for r in records if r["method"]==method]
        gaps={}
        for mode in MODES:
            scores=[]
            for r in results:
                a=np.frombuffer(b64decode(r["routes"][mode]),dtype=np.uint8).reshape(4,3,8,64)
                if a.max()>3:raise ValueError("Invalid code")
                scores.append(difference(a))
            gaps[mode]={k:np.array([s[k] for s in scores]) for k in ("gap","within","between")}
        def estimate(v):
            return interval(v[:,None,None])
        out[method]={k:dict(within=float(g["within"].mean()),between=float(g["between"].mean()),
                           gap=estimate(g["gap"]),first5=estimate(g["gap"][:5]))
                     for k,g in gaps.items()}
        for key in ("ordinary","half"):
            out[method][key+"_minus_disjoint"]=estimate(gaps[key]["gap"]-gaps["disjoint"]["gap"])
    return out


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("data","operator","out"):parser.add_argument(key,type=Path)
    parser.add_argument("--time-budget",type=float,default=1500)
    args=parser.parse_args()
    import torch
    torch.set_num_threads(1)
    start=time.monotonic()
    samplers,sets=supports(args.data)
    print("intersections",sets["ordinary"]["shared"],flush=True)
    batches=features(args.data,samplers)
    args.out.mkdir(parents=True,exist_ok=True)
    records=[]
    def save(path,record):
        tmp=path.with_suffix(".tmp")
        tmp.write_text(json.dumps(record,indent=2,allow_nan=False)+"\n",encoding="utf8")
        tmp.replace(path)
    for seed in range(200,210):
        for method in ("fl","hl"):
            path=args.out/f"{method}-{seed}.json"
            if path.exists():
                records.append(json.loads(path.read_bytes()))
                continue
            routes={}
            initial_states=set()
            begin=time.monotonic()
            first=None
            for mode in MODES:
                subset=[]
                for rep,(x,y) in enumerate(batches[mode]):
                    if rep==0 and first is not None:
                        subset.append(first)
                        continue
                    h,r=fit(seed,method,args.operator,x,y,start+args.time_budget)
                    if rep==0:first=r
                    initial_states.add(h)
                    subset.append(r)
                routes[mode]=b64encode(np.stack(subset,axis=1).tobytes()).decode("ascii")
            if len(initial_states)!=1:raise ValueError("Initialization mismatch")
            lib=args.operator/"main"/"libraries"/f"main_cifar_{method}_{seed}.json"
            record=dict(seed=seed,method=method,library_sha=sha256(lib.read_bytes()).hexdigest(),
                        init_sha=initial_states.pop(),steps=7*200,routes=routes,elapsed=time.monotonic()-begin)
            save(path,record)
            records.append(record)
            print(seed,method,"seconds",round(record["elapsed"],2),flush=True)
    save(args.out/"summary.json",dict(supports=sets,results=summarize(records),
        torch=str(torch.__version__),numpy=np.__version__,steps=sum(r["steps"] for r in records),
        seconds=sum(r["elapsed"] for r in records)))


if __name__=="__main__":
    main()

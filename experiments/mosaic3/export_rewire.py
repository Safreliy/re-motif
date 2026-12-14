"""Carry frozen routes to different supports. Only uses validation, on CPU."""
import argparse
from base64 import b64decode
from hashlib import sha256
import json
from pathlib import Path
import time
import numpy as np
import data
from export_disjoint import TASKS, supports, features
from stats import interval

MODES=("same","other","shuffled","initial","learned")
PAIRS=(("same","other"),("same","shuffled"),("same","initial"),
       ("learned","initial"),("same","learned"))


def digest(a):
    return sha256(a.tobytes()).hexdigest()


def validation(root,ids):
    import torch
    from controls import pixels
    x,y,_=data.raw(root,"cifar",False)
    forbidden={sha256(x[i]).digest() for i in ids.ravel()}
    if len(forbidden)!=ids.size:raise ValueError("Donor overlap")
    raw=np.array([data.ids_for(root,"cifar",t,"val") for t in TASKS])
    keep=np.array([[sha256(x[i]).digest() not in forbidden for i in row] for row in raw])
    a=pixels(torch.from_numpy(x[raw.ravel()]),64).reshape(*raw.shape,64)
    b=np.array([np.searchsorted(data.classes(root,"cifar",t),y[idx]) for t,idx in zip(TASKS,raw)])
    return a,b,keep,[data.idhash(row[k]) for row,k in zip(raw,keep)]


def choice(routes,seed,rep,mode):
    donor=routes[:,(rep+1)%3]
    if mode=="same":return donor
    if mode=="other":return np.roll(donor,-(1+rep),axis=0)
    if mode=="shuffled":
        rng=np.random.default_rng([seed,rep,90210])
        return rng.permuted(donor,axis=-1)
    if mode in ("initial","learned"):return None
    raise KeyError(mode)


def fit(operator,source,routes,rep,mode,support,query,deadline):
    import torch
    from train import defaults,make,groups
    seed=source["seed"]
    cfg=defaults(seed=seed,dataset="cifar",L=8,M=8,common_init=True,method="hl",
                 source=f"main_cifar_hl_{seed}")
    net=make(cfg,operator/"main"/"logs")
    initial=sha256()
    for name in ("addr_logits","route_logits","head","bias"):
        param=getattr(net,name).detach()
        if not torch.equal(param[0].expand_as(param),param):raise ValueError("Task starts differ")
        initial.update(param[0].numpy().tobytes())
    if initial.hexdigest()!=source["init_sha"]:raise ValueError("Start differs from donor")
    lib=net.library()
    selected=choice(routes,seed,rep,mode)
    if mode!="learned":
        net.route_logits.requires_grad_(False)
        if selected is not None:
            net.route_logits.copy_(torch.nn.functional.one_hot(torch.tensor(selected,dtype=torch.long),4))
        else:
            selected=net.route_logits.argmax(-1).numpy().astype("u1")
    opt=torch.optim.Adam(groups(net,cfg))
    x,y=support
    for step in range(200):
        if step%20==0 and time.monotonic()>deadline:raise TimeoutError("Time budget")
        opt.zero_grad(set_to_none=True)
        z=net(x,tau=.25**(step/199))
        loss=torch.nn.functional.cross_entropy(z.flatten(0,1),y.flatten())*4
        loss.backward()
        opt.step()
    if any(not torch.equal(lib[k],v) for k,v in net.library().items()):
        raise ValueError("Library changed")
    final=net.route_logits.argmax(-1).numpy().astype("u1")
    if not np.array_equal(final,routes[:,rep] if mode=="learned" else selected):
        raise ValueError("Unexpected routes")
    a,b,keep,_=query
    graph=net.compile_hard()
    z=graph(a)
    if not torch.isfinite(z).all():raise ValueError("Nonfinite")
    pred=z.argmax(-1).numpy().astype("u1")
    return dict(correct=((pred==b)&keep).sum(1).tolist(),pred=[digest(p[k]) for p,k in zip(pred,keep)],
                route_sha=digest(final),loss=float(loss.detach()))


def summarize(records):
    if sorted(r["seed"] for r in records)!=list(range(200,210)):raise ValueError("Incomplete seeds")
    n=np.asarray(records[0]["n"])
    if any(r["ids"]!=records[0]["ids"] or r["n"]!=n.tolist() for r in records):
        raise ValueError("Queries differ")
    m={mode:(np.array([[trial[mode]["correct"] for trial in r["trials"]] for r in records])*100/n
            ).transpose(2,0,1) for mode in MODES}
    effects={}
    for a,b in PAIRS:
        delta=m[a]-m[b]
        effects[a+"-"+b]=dict(crossed=interval(delta,len(PAIRS)),
                                banks=interval(delta.mean(axis=(0,2))[None,:,None]))
    return dict(n=n.tolist(),means={k:float(v.mean()) for k,v in m.items()},effects=effects,
                steps=sum(r["steps"] for r in records),seconds=sum(r["seconds"] for r in records))


def save(path,v):
    tmp=path.with_suffix(".part")
    tmp.write_text(json.dumps(v,indent=2,allow_nan=False)+"\n",encoding="utf8")
    tmp.replace(path)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("data","operator","donors","out"):p.add_argument(k,type=Path)
    p.add_argument("--time-budget",type=int,default=2200)
    args=p.parse_args()
    import torch
    torch.set_num_threads(1)
    deadline=time.monotonic()+args.time_budget
    samplers,summary=supports(args.data)
    fixed=json.loads((args.donors/"summary.json").read_bytes())
    if fixed["supports"]!=summary:raise ValueError("Donor IDs differ")
    batches=features(args.data,{"disjoint":samplers["disjoint"]})["disjoint"]
    query=validation(args.data,samplers["disjoint"])
    args.out.mkdir(parents=True,exist_ok=True)
    records=[]
    print("Queries",query[2].sum(1),flush=True)
    for seed in range(200,210):
        t=time.monotonic()
        src=(args.donors/f"hl-{seed}.json").read_bytes()
        source=json.loads(src)
        lib=args.operator/"main"/"libraries"/f"main_cifar_hl_{seed}.json"
        if source["seed"]!=seed or sha256(lib.read_bytes()).hexdigest()!=source["library_sha"]:
            raise ValueError("Library mismatch")
        routes=np.frombuffer(b64decode(source["routes"]["disjoint"]),dtype=np.uint8).reshape(4,3,8,64)
        out=args.out/f"hl-{seed}.json"
        base=dict(seed=seed,donors=sha256(src).hexdigest(),n=query[2].sum(1).tolist(),ids=query[3],
                  torch=str(torch.__version__),numpy=np.__version__,code=sha256(Path(__file__).read_bytes()).hexdigest())
        if out.exists():
            previous=json.loads(out.read_bytes())
            if any(previous[k]!=v for k,v in base.items()):raise ValueError("Cannot resume")
            records.append(previous)
            continue
        trials=[{mode:fit(args.operator,source,routes,rep,mode,batch,query,deadline) for mode in MODES}
                for rep,batch in enumerate(batches)]
        result=dict(**base,steps=200*3*len(MODES),seconds=time.monotonic()-t,trials=trials)
        save(out,result)
        records.append(result)
        print(seed,"seconds",round(result["seconds"],2),flush=True)
    save(args.out/"summary.json",summarize(records))


if __name__=="__main__":
    main()

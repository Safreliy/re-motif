"""Validation-only comparisons of eight shortcuts with single readout mixing. Plan 47ba9eb."""
import argparse
from base64 import b64decode,b64encode
import math
from pathlib import Path
import time

import torch
from torch.nn import functional as F

import data
from address_head import Readout
from episode_val import VALID,eval_batch
from episodes import digest,load,save
from export import MAGIC,pack,unpack
from head_bits import budget
from signal_val import MIX,SEEDS,REPS,seed_for,table


LAYER = b"ML3\x01"
NEW = (("fp32","layer"),("fixed","layer"),("fixed","mix"),("fp32","rms"),("fixed","rms"))


def rotate(lib,seed):
    w = lib["bank"]
    r = torch.randn(w.shape,generator=torch.Generator().manual_seed(710000+seed))
    r *= w.norm(dim=1,keepdim=True)/r.norm(dim=1,keepdim=True)
    torch.testing.assert_close(r.norm(dim=1),w.norm(dim=1))
    return dict(bank=r,defs=lib["defs"])


def predict(net,x,each,tau=1.,mode="ste"):
    a,b = net.body.matrices(tau,mode)
    h = x
    for u,v in zip(a.unbind(1),b.unbind(1)):
        y = h.bmm(u).tanh().bmm(v).tanh()
        h = (h+y)/math.sqrt(2) if each else y
    if not each:
        h = (h+x)/math.sqrt(2)
    m = net.matrix()
    return h.bmm(m[:,:-1])+m[:,None,-1]


def payload(net,lib,labels,each):
    m = net.matrix().detach().numpy()
    models = [dict(W=64,L=8,C=5,K=16,M=8,hier=True,route="learned",train_head=net.mode=="fp32",
                   head=m[j,:-1],bias=m[j,-1],class_ids=row["classes"],bank=lib["bank"].numpy(),
                   defs=lib["defs"].numpy(),indices=row["indices"],routes=row["routes"])
              for j,row in enumerate(net.rows(labels))]
    blob = pack(models)
    assert len(blob)*8==budget(True,net.mode,len(labels),2)["total"]
    return (LAYER if each else MIX)+blob[4:]


def decode(blob):
    if blob[:4] not in (LAYER,MIX):
        raise ValueError("unknown shortcut format")
    rows = unpack(MAGIC+blob[4:])
    if any(r["L"]!=8 or not r["hier"] or r["route"]!="learned" for r in rows):
        raise ValueError("incompatible graph")
    return rows,blob[:4]==LAYER


def initialize(seed,rep,lib,mode):
    seeds = [seed_for("map","cifar",k,seed,rep) for k in VALID]
    return Readout(lib,seeds,True,mode,depth=8)


def fit(root,lib,anchor,mixed,mode,variant):
    seed,rep = anchor["seed"],anchor["rep"]
    x,y,support,ids = eval_batch(root,rep)
    q,yq,queries,query = eval_batch(root,None)
    assert not support&queries and (ids,query)==(anchor["ids"],anchor["query"])==(mixed["ids"],mixed["query"])
    lib = rotate(lib,seed) if variant=="rms" else lib
    net = initialize(seed,rep,lib,mode)
    init = digest(net.body.addr_logits,net.body.route_logits)
    head = digest(net.matrix())
    old = anchor["runs"]["hl_"+mode]
    assert init==mixed["init"]==old["init"]
    assert head==old["start"]==anchor["runs"]["direct_"+mode]["start"]
    assert mixed["start"]==anchor["runs"]["hl_fp32"]["start"]
    if mode=="fixed":
        assert {k for k,_ in net.named_parameters()}=={"body.addr_logits","body.route_logits"}
    each = variant!="mix"
    opt = torch.optim.Adam([dict(params=[p],lr=.02 if n=="reals" else .1)
                            for n,p in net.named_parameters()])
    tic = time.monotonic()
    for i in range(200):
        opt.zero_grad(set_to_none=True)
        z = predict(net,x,each,.25**(i/199))
        (F.cross_entropy(z.flatten(0,1),y.flatten())*4).backward()
        opt.step()
    elapsed = time.monotonic()-tic
    with torch.no_grad():
        assert torch.equal(net.body.bank,lib["bank"]) and torch.equal(net.body.defs,lib["defs"])
        pred = predict(net,q,each,mode="hard").argmax(-1)
        train = predict(net,x,each,mode="hard").argmax(-1)
        assert torch.equal(pred,predict(net,q,each).argmax(-1))
        blob = payload(net,lib,[data.classes(root,"cifar",k) for k in VALID],each)
    return dict(mode=mode,variant=variant,seed=seed,rep=rep,steps=200,elapsed=elapsed,
        ids=ids,query=query,init=init,start=head,library=anchor["library"],
        bank_hash=digest(lib["bank"],lib["defs"]),packet=b64encode(blob).decode(),
        pred=pred.tolist(),support_pred=train.tolist(),correct=(pred==yq).sum(1).tolist(),
        support=(train==y).sum(1).tolist(),torch=torch.__version__)


def anchors(base,seed,rep,sha):
    a = load(base/"address-val"/f"heads-{seed}-{rep}.json.gz")
    b = load(base/"signal-val"/f"signal-mix-{seed}-{rep}.json.gz")
    assert all((x["seed"],x["rep"],x["library"])==(seed,rep,sha) for x in (a,b))
    return a,b


def run(root,folder,base,out):
    for seed in SEEDS:
        lib,sha = table(folder,"hl",seed)
        for rep in REPS:
            a,b = anchors(base,seed,rep,sha)
            for mode,variant in NEW:
                path = out/f"res-{mode}-{variant}-{seed}-{rep}.json.gz"
                if not path.exists():
                    save(path,fit(root,lib,a,b,mode,variant))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root")
    p.add_argument("libraries",type=Path)
    p.add_argument("--base",type=Path,default=Path("docs/mosaic3"))
    p.add_argument("--out",type=Path,default=Path("docs/mosaic3/residual-val"))
    args = p.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir(parents=True,exist_ok=True)
    run(args.root,args.libraries,args.base,args.out)

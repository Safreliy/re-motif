"""v08 validation-only discrete readout repeat. See aecae50."""
import argparse
from base64 import b64encode
from pathlib import Path
import time

import torch
from torch.nn import functional as F

import data
from address_head import Readout
from episode_val import VALID,eval_batch
from episodes import digest,load,save
from head_bits import MODES,pack
from probe import seed_for
from rate_val import table


SEEDS = range(200,210)
REPS = range(5)


def fit(root,lib,seed,rep,hl,mode):
    x,y,_,_ = eval_batch(root,rep)
    q,yq,_,_ = eval_batch(root,None)
    seeds = [seed_for("map","cifar",k,seed,rep) for k in VALID]
    net = Readout(lib,seeds,hl,mode,depth=8)
    params = list(net.named_parameters())
    if mode!="fp32":
        assert all(name.endswith("logits") for name,_ in params)
    steps = 200 if params else 0
    start = digest(net.matrix())
    init = digest(net.body.addr_logits,net.body.route_logits) if hl else None
    if steps:
        opt = torch.optim.Adam([dict(params=[p],lr=.02 if n=="reals" else .1) for n,p in params])
    tic = time.monotonic()
    for i in range(steps):
        opt.zero_grad(set_to_none=True)
        z = net(x,tau=.25**(i/199))
        (F.cross_entropy(z.flatten(0,1),y.flatten())*4).backward()
        opt.step()
    seconds = time.monotonic()-tic
    with torch.no_grad():
        pred = net.hard(q).argmax(-1)
        support = net.hard(x).argmax(-1)
        assert torch.equal(pred,net(q).argmax(-1))
        if hl:
            assert torch.equal(net.body.bank,lib["bank"]) and torch.equal(net.body.defs,lib["defs"])
        rows = net.rows([data.classes(root,"cifar",k) for k in VALID])
        packet = pack(hl,mode,lib["bank"],lib["defs"],rows,version=2)
        return dict(mode=mode,hl=hl,steps=steps,elapsed=seconds,start=start,init=init,
            params={n:p[0].numel() for n,p in params},packet=b64encode(packet).decode(),
            pred=pred.tolist(),support_pred=support.tolist(),correct=(pred==yq).sum(1).tolist(),
            support=(support==y).sum(1).tolist())


def run(root,folder,out):
    _,_,holdout,query = eval_batch(root,None)
    for seed in SEEDS:
        lib,sha = table(folder,"hl",seed)
        for rep in REPS:
            _,_,support,ids = eval_batch(root,rep)
            assert not support&holdout
            path = out/f"heads-{seed}-{rep}.json.gz"
            if path.exists():
                row = load(path)
                assert (row["library"],row["seed"],row["rep"],row["ids"],row["query"])==(
                    sha,seed,rep,ids,query)
                continue
            runs = {}
            for prefix,hl in (("hl_",True),("direct_",False)):
                for mode in MODES:
                    runs[prefix+mode] = fit(root,lib,seed,rep,hl,mode)
            assert len({v["init"] for v in runs.values() if v["hl"]})==1
            assert all(runs["hl_"+m]["start"]==runs["direct_"+m]["start"] for m in MODES)
            save(path,dict(seed=seed,rep=rep,library=sha,ids=ids,query=query,runs=runs,
                           torch=torch.__version__,elapsed=sum(v["elapsed"] for v in runs.values())))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root")
    parser.add_argument("libraries",type=Path)
    parser.add_argument("--out",type=Path,default=Path("docs/mosaic3/address-val"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir(exist_ok=True,parents=True)
    run(args.root,args.libraries,args.out)

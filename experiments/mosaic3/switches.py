"""CIFAR train-only switches. See docs/mosaic3/switches/PLAN.md (2cf7eaf)."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import data
from hierarchy import image_sets
from model import Mosaic, select
from probe import images, seed_for
from stats import interval


RULES = ("permute", "duplicate", "independent")
METHODS = ["fixed"] + [f"{rule}_{mode}" for rule in RULES for mode in ("random", "learned")]
TASKS = (8, 9, 10, 11)
SEEDS = range(110, 118)
REPS = range(3)


class Switches(Mosaic):
    """Pair the second sources across the two halves. First and output ports unchanged."""

    def __init__(self, method, seeds, library):
        if method not in METHODS:
            raise ValueError(method)
        super().__init__(T=len(seeds), hier=True, library=library, map_seed=seeds)
        self.method = method
        self.rule, _, self.route = method.partition("_")
        self.route = self.route or "fixed"
        r = .1 * torch.stack([torch.randn(self.L, self.W, 2,
            generator=torch.Generator().manual_seed((int(s)+29) % (2**63))) for s in seeds])
        if self.rule == "fixed":
            r.zero_()
        elif self.rule != "independent":
            r = r[:, :, :self.W//2].contiguous()
        del self.route_logits
        if self.route == "learned":
            self.route_logits = nn.Parameter(r)
        else:
            self.register_buffer("route_logits", r)
        self.initial_routes = self.bits()
        opposite = (self.targets[..., 1:] + self.W//2) % self.W
        self.sources = torch.cat((self.targets, opposite), -1)

    def matrices(self, tau=1., selection="hard"):
        t, l, w = self.T, self.L, self.W
        u, v = self.decode(tau, selection).unbind(3)
        # Select at the *pair* so exact ties also obey the complement constraint.
        mode = selection if self.route == "learned" else "hard"
        p = select(self.route_logits, tau, mode)
        if self.rule in ("permute", "duplicate"):
            p = torch.cat([p, p if self.rule == "permute" else p.flip(-1)], 2)
        if mode == "hard":
            second = self.sources[..., 1:].expand(t,-1,-1,-1).gather(-1,p.argmax(-1,keepdim=True))
            src = torch.cat((self.sources[..., :1].expand(t,-1,-1,-1), second), -1)
            coeff = u
        else:
            src = self.sources.expand(t, -1, -1, -1)
            coeff = torch.cat((u[..., :1], u[..., 1:] * p.unsqueeze(-2)), -1)
        idx = src.unsqueeze(-2).expand_as(coeff)
        a = u.new_zeros(t,l,2*w,w).scatter_(-1,idx.reshape(t,l,2*w,-1),coeff.reshape(t,l,2*w,-1))
        dst = self.targets[None,:,:,None,:].expand_as(v)
        b = v.new_zeros(t,l,2*w,w).scatter_(-1,dst.reshape(t,l,2*w,2),
            (v.transpose(-1,-2)/2**.5).reshape(t,l,2*w,2))
        return a.transpose(-1,-2), b

    def cost(self):
        c = super().cost()
        routes = 0 if self.rule == "fixed" else self.route_logits[0].numel()//2
        c["map_breakdown"].update(routes=routes, class_ids=40)
        c["map_bits"] = sum(c["map_breakdown"].values())
        c["shared_bits"] = c["bank_bits"] + 256
        return c

    @torch.no_grad()
    def export(self, task=0):
        info = super().export(task)
        info.update(method=self.method, routes=self.bits()[task].tolist())
        return info

    def bits(self):
        bit = self.route_logits.argmax(-1)
        if self.rule in ("permute", "duplicate"):
            return torch.cat([bit, bit if self.rule == "permute" else 1-bit], 2)
        return bit


def reference(row, x):
    """NumPy FP64, explicit gather and sum at each output before shared tanh."""
    w = row["W"]
    bank = np.asarray(row["bank"], dtype=np.float64)
    weights = bank[np.array(row["defs"])[row["indices"]]]
    h = np.asarray(x,dtype=np.float64)
    i = np.arange(w)
    fanout = []
    live = np.eye(w,dtype=bool)
    for l, (uv, bit) in enumerate(zip(weights, row["routes"])):
        d = 2**(l%4)
        j = (i + d + (w//2)*np.asarray(bit)) % w
        fanout.append(1 + np.bincount(j,minlength=w))
        ports = np.stack((h,h[:,j]),-1)
        z = np.tanh(np.einsum("nwi,woi->nwo",ports,uv[:,0]))
        y = np.einsum("nwi,woi->nwo",z,uv[:,1])
        h = np.tanh((y[:,:,0] + np.roll(y[:,:,1], d, axis=1))/np.sqrt(2))
        links = np.stack((live,live[:,j]),-1)
        for stage in range(2):
            links = np.any(links[:,:,None,:] & (uv[None,:,stage]!=0),axis=-1)
        live = links[:,:,0] | np.roll(links[:,:,1], d, axis=1)
    reached = live @ (np.asarray(row["head"])!=0)
    return h @ row["head"] + row["bias"], np.array(fanout), reached


def library(path, seed):
    record = json.loads((path/f"rotate-hl-{seed}.json").read_text())
    assert record["method"] == "hl" and record["seed"] == seed
    return dict(bank=torch.tensor(record["bank"]),defs=torch.tensor(record["definitions"]["old"]))


def digest(*arrays):
    return hashlib.sha256(b"".join(np.asarray(a).tobytes() for a in arrays)).hexdigest()


def ids(root, rep):
    info = {"overlap":image_sets(root,rep)}
    for name,split,shots in [("support","train",20),("query","val",None)]:
        info[name] = [digest(np.asarray(data.load(root,"cifar",k,split,shots,rep)[2],dtype="<i8"))
                      for k in TASKS]
    return info


def train(root, lib, seed, rep, method):
    x,y = images(root,TASKS,20,rep=rep)
    q,labels = images(root,TASKS,split="val")
    net = Switches(method,[seed_for("map","cifar",k,seed,rep) for k in TASKS],lib)
    init = digest(net.addr_logits.detach(),net.head.detach(),net.bias.detach())
    opt = torch.optim.Adam([dict(params=[p],lr=.1 if "logits" in n else .02)
                            for n,p in net.named_parameters()])
    tic = time.monotonic()
    for i in range(200):
        opt.zero_grad()
        pred = net(x,tau=.25**(i/199))
        (F.cross_entropy(pred.flatten(0,1),y.flatten())*len(TASKS)).backward()
        opt.step()
    sec = time.monotonic()-tic
    with torch.no_grad():
        hard = net.compile_hard()
        query = hard(q)
        assert torch.equal(query,net(q))
        result = []
        for j,k in enumerate(TASKS):
            row = net.export(j)
            z,fanout,paths = reference(row,q[j].numpy())
            error = float(np.max(np.abs(z-query[j].numpy())))
            assert error < 1e-4 and paths.all()
            assert np.array_equal(z.argmax(-1),query[j].argmax(-1).numpy())
            counts = np.bincount(fanout.flatten(),minlength=4)[1:]
            bits = np.array(row["routes"])
            result.append(dict(task=k,correct=int((query[j].argmax(-1)==labels[j]).sum()),
                support=int((hard(x)[j].argmax(-1)==y[j]).sum()),live=int(paths.sum()),
                error=error,fanout=counts.tolist(),far=int(bits.sum()),
                changed=int((bits!=row["initial_routes"]).sum()),pred=z.argmax(-1).tolist(),
                model={n:row[n] for n in ("indices","routes","initial_routes","head","bias")}))
    return dict(method=method,init=init,cost=net.cost(),elapsed=sec,steps=200,tasks=result)


def files(out):
    for rep in REPS:
        for seed in SEEDS:
            yield rep,seed,out/f"switch-{seed}-{rep}.json.gz"


def run(root, out, source):
    check = {rep:ids(root,rep) for rep in REPS}
    for rep,seed,path in files(out):
        if path.exists():
            record = json.loads(gzip.decompress(path.read_bytes()))
            assert (record["seed"],record["rep"],record["ids"]) == (seed,rep,check[rep])
            continue
        lib = library(source,seed)
        runs = {method:train(root,lib,seed,rep,method) for method in METHODS}
        assert len({row["init"] for row in runs.values()})==1
        for rule in RULES:
            for a,b in zip(runs[rule+"_random"]["tasks"],runs[rule+"_learned"]["tasks"]):
                assert a["model"]["routes"] == b["model"]["initial_routes"]
        record = dict(seed=seed,rep=rep,ids=check[rep],torch=torch.__version__,runs=runs,
                      bank_sha=digest(lib["bank"],lib["defs"]))
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(gzip.compress(json.dumps(record,separators=(",",":")).encode(),mtime=0))
        tmp.replace(path)
        print(path.name, round(sum(r["elapsed"] for r in runs.values()),2),flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root")
    p.add_argument("--out",type=Path,default=Path("docs/mosaic3/switches"))
    p.add_argument("--source",type=Path,default=Path("docs/mosaic3/probe"))
    args = p.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir(exist_ok=True,parents=True)
    run(args.root,args.out,args.source)


if __name__ == "__main__":
    main()

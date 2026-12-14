"""CPU development probe. Only CIFAR-100 source categories, never the official test."""
import argparse
import hashlib
import json
import time
from functools import lru_cache
from pathlib import Path

import torch
from torch.nn import functional as F

import data
from graph import diagnostics
from model import Mosaic


def seed_for(*keys):
    return int(hashlib.sha256(json.dumps(keys).encode()).hexdigest()[:8], 16)


@lru_cache(None)
def images(root, tasks, shots=None, split="train", rep=0):
    assert set(tasks).issubset(set(range(12))) and split in ("train", "val")
    pairs = []
    for task in tasks:
        x, y, _ = data.load(root, "cifar", task, split, shots, rep)
        pooled = F.adaptive_avg_pool2d(torch.from_numpy(x).float().mean(1)/127.5-1, 8)
        pairs.append((pooled.flatten(1), torch.from_numpy(y)))
    return tuple(torch.stack(a) for a in zip(*pairs))


def fit(root, method, seed, cfg, library, steps, rep=0):
    pretrain = library is None
    tasks = tuple(range(8)) if pretrain else tuple(range(8, 12))
    t = len(tasks)
    shots = None if pretrain else 20
    x, y = images(root, tasks, shots, rep=rep)
    q, labels = images(root, tasks, split="val")
    gen = torch.Generator().manual_seed(seed_for("batch", seed, rep, "cifar", tasks, shots))
    ids = torch.randint(x.size(1), (steps, t, 128), generator=gen)
    task = torch.arange(t)[:, None]
    net = Mosaic(hier=method[0]=="h", route="learned" if method[1]=="l" else "fixed",
                 T=t, seed=seed, map_seed=[seed_for("map", "cifar", k, seed, rep) for k in tasks],
                 library=library, **cfg.get("model", {}))
    start_hash = hashlib.sha256()
    for p in (net.route_logits, net.addr_logits, net.head, net.bias):
        start_hash.update(p.detach().numpy().tobytes())
    opt = torch.optim.Adam([dict(params=[p], lr=cfg.get(n, .1 if "logits" in n else
                             .01 if n=="bank" else .02)) for n, p in net.named_parameters()])
    trace = []
    discrete = {k:p for k,p in net.named_parameters() if "logits" in k}
    tic = time.monotonic()
    for step in range(steps):
        z, target = (x[task, ids[step]], y[task, ids[step]]) if pretrain else (x, y)
        old = {k:p.argmax(-1) for k,p in discrete.items()}
        opt.zero_grad()
        tau = cfg.get("tau", .25)**(step/(steps-1))
        logits = net(z, tau=tau)
        loss = F.cross_entropy(logits.flatten(0,1), target.flatten())
        ((loss + net.penalty())*t).backward()
        opt.step()
        if step+1 in (1, 10, 50, steps//2, steps):
            with torch.no_grad():
                acc = (net.compile_hard()(q).argmax(-1)==labels).float().mean(1)
                train = (net.compile_hard()(x).argmax(-1)==y).float().mean(1)
                info = diagnostics(net)
                unique = None
                if net.hier:
                    unique = len(torch.unique(net.library()["defs"].flatten(1), dim=0))
                trace.append(dict(step=step+1, loss=loss.item(), acc=acc.tolist(), train=train.tolist(),
                    grad={k:p.grad.norm().item() for k,p in net.named_parameters()},
                    churn={k:(old[k]!=p.argmax(-1)).float().mean().item() for k,p in discrete.items()},
                    unique=unique, bank_rms=net.bank.square().mean().sqrt().item(),
                    macro=[a.get("macro") for a in info] if net.hier else [],
                    row=[a["row"] for a in info],
                    changed=[a["route_changed"] for a in info]))
    return net.library(), dict(tasks=tasks, steps=steps, trace=trace, init=start_hash.hexdigest(), elapsed=time.monotonic()-tic)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root")
    parser.add_argument("out", type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, default=[100])
    parser.add_argument("--methods", nargs="+", default=["hl", "hf", "fl", "ff"])
    parser.add_argument("--settings", type=json.loads, default={"base":{}})
    parser.add_argument("--source", type=int, default=1000)
    parser.add_argument("--adapt", type=int, default=200)
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir(exist_ok=True, parents=True)
    for seed in args.seeds:
        for name, cfg in args.settings.items():
            for method in args.methods:
                dst = args.out/f"{name}-{method}-{seed}.json"
                if dst.exists():
                    raise FileExistsError(dst)
                lib, source = fit(args.root, method, seed, cfg, None, args.source)
                _, adapt = fit(args.root, method, seed, cfg, lib, args.adapt)
                row = dict(name=name, seed=seed, cfg=cfg, method=method, source=source, adapt=adapt,
                           torch=torch.__version__)
                tmp = dst.with_suffix(".tmp")
                tmp.write_text(json.dumps(row, separators=(",", ":"))+"\n")
                tmp.replace(dst)
                print(dst, *(round(sum(a["trace"][-1]["acc"])/len(a["tasks"]), 4)
                             for a in (source, adapt)), flush=True)


if __name__ == "__main__":
    main()

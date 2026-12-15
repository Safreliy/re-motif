"""Dev-only CE11r diagnostic. Stop changing routes after k optimizer steps.

Use a private runner process, outside the ce/ selection tree. Train all other
parameters with the original schedule. Check both endpoint configurations
against the original axes_random and axes runs.
"""
from argparse import ArgumentParser, Namespace
import json
from pathlib import Path
from unittest.mock import patch

import torch

from . import __main__ as runner
from .adapter import Suffix
from .replay import digest


STEPS = (0,1,84,168,336)


class Tracked(Suffix):
    def __init__(self,*args,lock,**kwargs):
        super().__init__(*args,**kwargs)
        self.lock = lock
        self.history = []

    @torch.no_grad()
    def capture(self):
        x = torch.stack([m.priority for m in self.mods])
        order = x.argsort(dim=-1,stable=True)
        self.history.append(order[:,[0,-1]].short())

    def forward(self,x,mask):
        if len(self.history)==self.lock:
            for m in self.mods:
                m.priority.requires_grad_(False)
        self.capture()
        return super().forward(x,mask)


def fit_with_lock(model,method,args,seed,data,batches,membership):
    k = int(method.removeprefix("lock"))
    if k<0 or k>len(batches) or args.changes!=1:
        raise ValueError("one replacement per layer, k in [0,steps]")
    instances = []

    def construct(*a,**kw):
        instance = Tracked(*a,lock=k,**kw)
        instances.append(instance)
        return instance

    with patch.object(runner,"Suffix",construct):
        spec,metrics = original_fit(model,"axes",args,seed,data,batches,membership)
    instance, = instances
    instance.capture()
    history = torch.stack(instance.history).cpu()
    changed = (history[1:]!=history[:-1]).any(-1)
    if changed[k:].any() or len(history)!=len(batches)+1:
        raise ValueError("route was not frozen")
    for j,(removed,donor) in enumerate(history[-1].tolist()):
        i = instance.start+j
        addr = spec["layers"][i]["route"]
        if int(addr[removed]) != i*len(addr)+donor:
            raise ValueError("logged donor differs from exported map")
    metrics.update(lock_step=k,changed_per_step=changed.sum(-1).tolist(),
                   changes_per_layer=changed.sum(0).tolist(),local_routes=history.tolist(),
                   first_layer=instance.start)
    return spec,metrics


original_fit = runner.fit


def experiment(reference,out):
    cfg = json.loads((reference/"summary.json").read_text("utf-8"))["args"]
    if cfg["steps"]!=336 or cfg["domain"]!="fiqa" or cfg["objective"]!="smooth":
        raise ValueError("expected CE11r")
    if out.resolve()==reference.resolve() or (out/"summary.json").exists():
        raise ValueError("use a fresh diagnostic directory")
    cfg.update(out=str(out),methods=",".join(f"lock{k}" for k in STEPS))
    with patch.object(runner,"fit",fit_with_lock):
        runner.main(Namespace(**cfg))
    checks = {}
    for seed in (81,82,83):
        for step,old in [(0,"axes_random"),(336,"axes")]:
            new = out/f"lock{step}.{seed}.pt"
            ref = reference/f"{old}.{seed}.pt"
            a,b = [torch.load(path,map_location="cpu",weights_only=True) for path in (new,ref)]
            checks[new.name] = dict(reference=ref.as_posix(),
                tensors_equal=digest(a["layers"])==digest(b["layers"]),
                ranks_equal=runner.sha(new.with_suffix(".dev.jsonl"))==runner.sha(ref.with_suffix(".dev.jsonl")))
    runner.save_json(out/"endpoints.json",checks)
    print(checks,flush=True)


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--reference",type=Path,default=Path("ce/fiqa11r"))
    parser.add_argument("--out",type=Path,default=Path("diag/early_lock"))
    a = parser.parse_args()
    experiment(a.reference,a.out)

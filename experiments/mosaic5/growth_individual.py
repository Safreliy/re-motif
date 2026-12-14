"""Ablate one grown definition at a time, in direct or nested calls only."""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch

from model_pilot import load_transfer
from torch.nn import functional as F

import data
from growth_audit import summarize, _port_info
from growth_damage import _metadata, centered_rms
from model import BASE, Mosaic


@torch.no_grad()
def change(model, kind, nested):
    """Replace outputs with the first primitive ancestor in the same local binding."""
    trial = copy.deepcopy(model)
    ancestor, _, _ = _metadata(model.defs)
    ports = {p for p, (t, _, _) in enumerate(_port_info(model.defs)) if t == kind}
    assert ports and kind >= BASE
    if nested:
        defs = copy.deepcopy(model.defs)
        for definition in defs:
            for out in definition:
                for edge in out:
                    if edge[0] in ports:
                        edge[0] = ancestor[edge[0]]
        trial.set_defs(defs)
    else:
        # Leave all previously compiled references inside descendants unchanged.
        for p in ports:
            trial.expansion[p].copy_(model.expansion[ancestor[p]])
    assert torch.equal(trial.routes, model.routes)
    assert torch.equal(trial.head.weight, model.head.weight)
    return trial


@torch.no_grad()
def inspect(path, train, batch):
    meta = json.loads(path.read_bytes())
    assert meta["split"] == "validation" and meta["task"] in ("c10", "c11")
    ck = load_transfer(path.with_suffix(".pt"))
    model = Mosaic(**ck["config"]).set_map(ck["hard"])
    model.load_state_dict(ck["state"])
    model.eval()
    assert model.hard_map() == ck["hard"]
    with np.load(path.with_suffix(".npz")) as a:
        x = torch.from_numpy(train[a["example_id"]]).float().sub_(127.5).div_(127.5)
        y = torch.as_tensor(a["y"]).long()
        pred = torch.as_tensor(a["pred"]).long()
    def logits(net):
        return torch.cat([net(z) for z in x.split(batch)])
    ref = logits(model)
    assert torch.equal(ref.argmax(-1), pred)
    base = pred == y
    stats = summarize(ck["hard"])["types"]
    ports = _port_info(model.defs)
    ancestor, _, _ = _metadata(model.defs)
    for kind in range(BASE, BASE + len(model.defs)):
        donors = {p: ancestor[p] for p,(t, _, _) in enumerate(ports) if t == kind}
        depth = max(d for t, d, _ in ports if t == kind)
        for usage in ("direct", "nested"):
            calls = stats.get(kind, {}).get(usage, 0)
            result = logits(change(model, kind, usage == "nested")) if calls else ref
            selected = result.argmax(-1)
            correct = selected == y
            yield dict(id=meta["id"], task=meta["task"], bank=meta["bank"], source=meta["source"],
                       support=meta["support"], kind=kind, generation=depth, usage=usage,
                       calls=calls, donors=donors, types=len(model.defs), n=len(y), base=int(base.sum()), correct=int(correct.sum()),
                       delta_pp=100 * (int(correct.sum()) - int(base.sum())) / len(y),
                       lost=int((base & ~correct).sum()), gained=int((~base & correct).sum()),
                       changed=int((pred != selected).sum()), rms=centered_rms(result, ref),
                       delta_ce=float(F.cross_entropy(result, y) - F.cross_entropy(ref, y)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("archive", type=Path)
    p.add_argument("--method", default="frequency_modal")
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--threads", type=int, default=2)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    files = [f for f in sorted(args.directory.glob("*.json"))
             if json.loads(f.read_bytes()).get("method") == args.method]
    assert len(files) == 18
    train = data.read(args.archive, "c100")[0]["train"]
    for f in files:
        for row in inspect(f, train, args.batch):
            print(json.dumps(row, allow_nan=False, separators=(",", ":")), flush=True)

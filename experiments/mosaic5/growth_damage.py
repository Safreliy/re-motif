"""Validation-only causal interventions on a fixed hard transfer graph and readout."""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

import data
from model import BASE, Mosaic
from growth import hard_ids


def _metadata(defs):
    parent = list(range(BASE))
    depth = [0] * BASE
    children = [[] for _ in range(BASE)]
    for d in defs:
        for out in d:
            parent.append(parent[out[0][0]])
            children.append([c for c, _, _ in out])
            depth.append(1 + max(depth[c] for c in children[-1]))
    return parent, depth, children


def _permuted(defs, seed):
    """Independently permute the nine input positions per grown output.

    When an altered child is called from a parent, invert the child's
    permutation in that call's input binding. The effective coefficients of
    every port are permuted exactly once, preserving all norms and arities.
    """
    gen = torch.Generator().manual_seed(seed)
    inverse = [list(range(9)) for _ in range(BASE)]
    trial = copy.deepcopy(defs)
    for definition in trial:
        for output in definition:
            perm = torch.randperm(9, generator=gen)
            for branch in output:
                child, binding, _ = branch
                branch[1] = [int(perm[binding[i]]) for i in inverse[child]]
            inverse.append(perm.argsort().tolist())
    return trial


@torch.no_grad()
def perturb(model, condition, seed):
    """Apply interventions to port implementations, leaving deployed IDs unchanged."""
    m = copy.deepcopy(model)
    parent, depth, children = _metadata(m.defs)
    visits = torch.bincount(hard_ids(m).flatten(), minlength=len(depth)).tolist()
    if condition in ("nested", "weak"):
        defs = copy.deepcopy(m.defs)
        count = 0
        for port, output in enumerate((o for d in defs for o in d), BASE):
            for edge in output:
                if edge[0] >= BASE:
                    edge[0] = parent[edge[0]]
                    count += visits[port]
        m.set_defs(defs)
        if condition == "weak":
            # Matched attenuation. Q is the bypass and P the trained program.
            # Normalize after scaling only the raw residual due to nesting.
            m.expansion.lerp_(model.expansion, 0.25)
    elif condition == "random":
        m.set_defs(_permuted(m.defs, seed))
        a = model.expansion @ model.bank.taps.flatten()
        b = m.expansion @ m.bank.taps.flatten()
        torch.testing.assert_close(a.sort(-1).values, b.sort(-1).values, atol=2e-6, rtol=1e-5)
        count = sum(visits[BASE:])
    elif condition in ("direct1", "direct2", "all"):
        levels = dict(direct1=[1], direct2=[2], all=[1, 2])[condition]
        count = 0
        for i in range(BASE, len(parent)):
            if depth[i] in levels:
                # Replacing direct calls alone must leave the already-expanded
                # programs of the other outputs intact, even if they call i.
                m.expansion[i].copy_(model.expansion[parent[i]])
                count += visits[i]
    elif condition == "base":
        count = 0
    else:
        raise ValueError(condition)
    assert torch.equal(hard_ids(m), hard_ids(model))
    assert torch.equal(m.head.weight, model.head.weight)
    return m, count


@torch.no_grad()
def centered_rms(logits, baseline):
    delta = (logits - baseline).double()
    return float((delta - delta.mean(-1, keepdim=True)).square().mean().sqrt())


@torch.no_grad()
def run(directory, pixels, methods, batch, attenuation=False):
    for filename in sorted(directory.glob("*.json")):
        job = json.loads(filename.read_bytes())
        if job["method"] not in methods:
            continue
        assert job["split"] == "validation" and job["task"] in ("c10", "c11")
        ckpt = torch.load(filename.with_suffix(".pt"), map_location="cpu", weights_only=True)
        m = Mosaic(**ckpt["config"]).set_map(ckpt["hard"])
        m.load_state_dict(ckpt["state"])
        m.eval()
        with np.load(filename.with_suffix(".npz")) as a:
            x = torch.from_numpy(pixels[a["example_id"]]).float().sub_(127.5).div_(127.5)
            y = torch.as_tensor(a["y"]).long()
            predictions = torch.as_tensor(a["pred"]).long()
        seed = job["bank"] + 553
        conditions = ("base", "direct1", "nested", "direct2", "all", "random")
        if attenuation:
            conditions = ("base", "nested", "weak")
        for condition in conditions:
            variant, edits = perturb(m, condition, seed)
            logits = torch.cat([variant(z) for z in x.split(batch)])
            pred = logits.argmax(-1)
            record = dict(id=job["id"], bank=job["bank"], task=job["task"],
                          method=job["method"], support=job["support"],
                          condition=condition, seed=seed, edits=edits, n=len(y),
                          correct=int((pred == y).sum()), changed=int((pred != predictions).sum()),
                          ce=float(F.cross_entropy(logits, y)), by_class=[
                              int(((y == i) & (pred == i)).sum()) for i in range(logits.size(-1))])
            if condition == "base":
                assert record["changed"] == 0, record
                original = logits
            if attenuation:
                if condition == "nested":
                    bypass = logits
                if condition != "base":
                    rms = centered_rms(logits, original)
                    record.update(slots=hard_ids(m).numel(),
                                  rms=rms, rms_per_100=rms * 100 / edits if edits else None)
                if condition == "weak":
                    rms = centered_rms(logits, bypass)
                    record.update(rms_vs_bypass=rms, weak_per_100=rms * 100 / edits if edits else None,
                                  changed_vs_bypass=int((pred != bypass.argmax(-1)).sum()))
            yield record


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("archive", type=Path)
    p.add_argument("--methods", nargs="+", default=["grow", "grow_m"])
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--attenuation", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    train = data.read(args.archive, "c100")[0]["train"]
    for row in run(args.directory, train, args.methods, args.batch, args.attenuation):
        print(json.dumps(row, allow_nan=False, separators=(",", ":")), flush=True)

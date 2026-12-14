"""Independent nested oracle on real validation checkpoints. No model selection."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from model_pilot import load_transfer

import data
from model import Mosaic
from reference import reference


class Capture(Mosaic):
    def _mix(self, stencil):
        self.stencil = stencil
        return super()._mix(stencil)


def verify(path, pixels, batch=2):
    meta = json.loads(path.read_bytes())
    if meta.get("split") != "validation" or meta["task"] not in ("c10", "c11"):
        raise ValueError("only c10/c11 validation permitted")
    ckpt = load_transfer(path.with_suffix(".pt"))
    model = Capture(**ckpt["config"]).set_map(ckpt["hard"])
    model.load_state_dict(ckpt["state"])
    model.eval()
    assert model.hard_map() == ckpt["hard"]
    with np.load(path.with_suffix(".npz")) as results:
        rows = np.linspace(0, len(results["pred"]) - 1, batch, dtype=int)
        ids = results["example_id"][rows]
        expected = torch.from_numpy(results["logits"][rows])
    x = torch.from_numpy(pixels[ids]).float().sub_(127.5).div_(127.5)
    return compare(model, x, expected, meta, ids)


def compare(model, x, expected, meta, ids, record_classes=False):
    with torch.no_grad():
        real = model(x)
        n_errors = int((real.argmax(-1) != expected.argmax(-1)).sum())
    model.double()
    x = x.double().requires_grad_()
    f = model(x)
    leaves = []
    r = reference(model, x, leaves)
    weights = torch.linspace(-1, 1, f.numel(), dtype=f.dtype).reshape_as(f)
    parameters = [x, *model.bank.parameters(), *model.head.parameters()]
    oracle_params = [p for p in parameters if p is not model.bank.taps]
    actual = torch.autograd.grad((f * weights).sum(), [*parameters, model.stencil], retain_graph=True)
    g = torch.autograd.grad((r * weights).sum(), [*oracle_params, *[v for _, v in leaves]])
    summed = torch.zeros_like(model.bank.taps)
    for (i, _), v in zip(leaves, g[len(oracle_params):]):
        summed[i] += v
    reconstructed = []
    values = iter(g)
    for p in parameters:
        reconstructed.append(summed if p is model.bank.taps else next(values))
    max_error = max(float((a - b).abs().max()) for a, b in zip(actual, reconstructed))
    # Separate pathwise contributions to the one shared parameter table.
    partial = []
    for l, h in ((0, 2), (2, 6)):
        v = torch.zeros_like(actual[-1])
        v[l:h] = actual[-1][l:h]
        partial.append(torch.autograd.grad(model.stencil, model.bank.taps, v, retain_graph=True)[0])
    shared_error = float((sum(partial) - summed).abs().max())
    active_both = torch.stack([p.abs().sum(-1) > 0 for p in partial]).all(0)
    err = float((f - r).abs().max().detach())
    if max(err, max_error, shared_error) > 1e-9:
        raise ValueError("oracle discrepancy")
    row = dict(id=meta["id"], method=meta["method"], ids=ids.tolist(),
                checkpoint=meta["pt_sha"], fp32_max=float((real - expected).abs().max()),
                prediction_differences=n_errors, logits=err, gradients=max_error,
                tied=shared_error, active_both=active_both.nonzero().flatten().tolist(),
                tap_l2=[float(v.norm()) for v in partial])
    if record_classes:
        row["classes"] = {name:value.argmax(-1).tolist() for name, value in (
            ("rtx32", expected), ("cpu32", real), ("cpu64", f), ("oracle64", r))}
        row["cpu64_vs_rtx32"] = float((f.detach() - expected).abs().max())
    return row


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("archive", type=Path)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--methods", nargs="+")
    args = p.parse_args()
    torch.set_num_threads(1)
    train = data.read(args.archive, "c100")[0]["train"]
    for path in sorted(args.directory.glob("*.json")):
        meta = json.loads(path.read_bytes())
        if meta.get("split") != "validation" or args.methods and meta["method"] not in args.methods:
            continue
        row = verify(path, train, args.batch)
        print(json.dumps(row, allow_nan=False, separators=(",", ":")), flush=True)

"""Dev interventions on the final assembly. No training steps and no test access."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

if __package__:
    from .model import Config, Model
else:
    from model import Config, Model


def dev_batch(data, batch, seq, device):
    stream = np.fromfile(data / "dev.bin", dtype="<u2")
    offsets = np.fromfile(data / "dev.idx", dtype="<i8")
    rows, docs = [], []
    for i, (a,b) in enumerate(zip(offsets, offsets[1:])):
        if b-a < 2:
            continue
        part = stream[a:min(b,a+seq+1)].astype(np.int64)
        rows.append(np.pad(part, (0,seq+1-len(part)), constant_values=-100))
        docs.append(i)
        if len(rows) == batch:
            break
    arr = torch.tensor(np.stack(rows), device=device)
    return arr[:, :-1].clamp_min(0), arr[:, 1:], docs


def diagnose(model, x, y, amp=False):
    model.eval()
    ffn = model.ffn
    bank = ffn.bank
    routes = ffn.routes.clone()
    count = len(bank.up)
    valid = y.ne(-100)
    tokens = int(valid.sum())
    calls = []
    retained = []
    def capture(_, args, output):
        inputs, ids = args[:2]
        calls.append((ids.detach().clone(), inputs.detach(), output.detach()))

    def probe(layer, down):
        down.retain_grad()
        retained.append((layer, down))

    def loss():
        with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=amp):
            logits = model(x)
            return F.cross_entropy(logits.float().transpose(1,2), y, reduction="sum")

    model.zero_grad(set_to_none=True)
    hook = bank.register_forward_hook(capture)
    original_probe = getattr(ffn, "probe", None)
    try:
        if hasattr(ffn, "probe"):
            ffn.probe = probe
        base = loss()
        (base/tokens).backward()
    finally:
        hook.remove()
        if hasattr(ffn, "probe"):
            ffn.probe = original_probe
    nll = float(base.detach())
    trace = [ids.tolist() for ids,_,_ in calls]
    if [i for ids in trace for i in ids] != routes.flatten().tolist():
        raise ValueError("actual bank calls differ from declared graph")
    grads = bank.down.grad.detach()
    result = dict(graph=model.graph(), trace=trace, tokens=tokens, nll_sum=nll,
                  ppl=math.exp(nll/tokens), down_grad_norm=grads.flatten(1).norm(dim=1).tolist(),
                  bf16=amp, budget=model.budget(x.size(1)))
    if retained:
        per_slot = torch.stack([w.grad for _,w in retained])
        summed = torch.zeros_like(grads).index_add_(0, routes.flatten(), per_slot.flatten(0,1))
        result["gradient_sum_error"] = float((summed-grads).norm()/grads.norm().clamp_min(1e-20))
        result["slot_grad_norm"] = per_slot.flatten(2).norm(dim=2).tolist()
        result["conflict"] = []
        for b in range(count):
            rows = per_slot[routes == b].flatten(1)
            unit = F.normalize(rows)
            cos = unit @ unit.T
            pairs = torch.triu_indices(len(rows), len(rows), offset=1)
            result["conflict"].append(dict(block=b, slots=(routes == b).nonzero().tolist(),
                                           pair_cos=cos[pairs[0], pairs[1]].tolist()))

    with torch.no_grad():
        # Feed identical valid positions from every stage to all primitives.
        samples = torch.cat([v[valid][:128] for _,v,_ in calls])
        vectors = torch.stack([bank(samples, routes.new_tensor([i])).flatten()
                               for i in range(count)]).float()
        unit = F.normalize(vectors)
        result["output_cos"] = (unit @ unit.T).tolist()
        result["output_rms"] = vectors.square().mean(dim=1).sqrt().tolist()
        counts = torch.bincount(torch.cat([a for a,_,_ in calls]), minlength=count)
        probs = counts.float()/counts.sum()
        result.update(counts=counts.tolist(), unused=int((counts==0).sum()),
                      max_fraction=float(probs.max()), effective_blocks=float(
                          (-(probs*probs.clamp_min(1e-20).log()).sum()).exp()))
        result["interventions"] = []
        def record(kind, index=None):
            value = float(loss())
            result["interventions"].append(dict(kind=kind, index=index, nll_sum=value,
                                                 delta_nll_per_token=(value-nll)/tokens,
                                                 ppl_ratio=math.exp((value-nll)/tokens)))
        for b in range(count):
            saved = bank.down[b].clone()
            try:
                bank.down[b].zero_()
                record("disable_block", b)
            finally:
                bank.down[b].copy_(saved)
        for i in range(len(routes)):
            def disable(_, args, output):
                if args[1] == i:
                    return torch.zeros_like(output)
            hook = ffn.register_forward_hook(disable)
            try:
                record("disable_ffn", i)
            finally:
                hook.remove()
        try:
            ffn.routes.copy_(routes.roll(1, dims=0))
            record("rotate_layers")
            ffn.routes.copy_((routes+1) % count)
            record("rotate_ids")
        finally:
            ffn.routes.copy_(routes)
        record("restored")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--bf16", action="store_true")
    args = parser.parse_args()
    state = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    digest = hashlib.sha256((args.data/"data.json").read_bytes()).hexdigest()
    if digest != state["data_sha256"]:
        raise ValueError("different dataset")
    cfg = state["config"]
    mc = Config(**dict(cfg["model"], seed=cfg["seed"]))
    model = Model(mc)
    model.load_state_dict(state["model"], strict=True)
    model.to(args.device)
    x,y,docs = dev_batch(args.data,args.batch,cfg.get("seq",mc.seq),args.device)
    if args.device.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = False
    report = diagnose(model,x,y,args.bf16)
    report.update(step=state["step"], config=cfg, data_sha256=digest, dev_docs=docs,
                  checkpoint_sha256=hashlib.sha256(args.ckpt.read_bytes()).hexdigest())
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()

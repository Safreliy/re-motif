"""Label-free post-pruning distillation. Final biases are folded into existing files."""
import math
import random
import time
import torch
from torch.nn import functional as F
from .compact import encode


@torch.no_grad()
def capture_targets(model, batches):
    return [encode(model, batch).detach() for batch in batches]


@torch.enable_grad()
def fit_bias(model, batches, targets, manifest, steps=96, lr=.002, seed=17,
             gains=None, docs=None, temperature=.025, factors=None, rank=4):
    """Tune the output bias and optionally one multiplier per retained channel.

    Use FP32 master values. Train through all remaining blocks even when the
    last layers are frozen. The resulting model uses ordinary linear layers.
    """
    start = time.perf_counter()
    if steps < 1 or len(batches) != len(targets) or not batches:
        raise ValueError("Nonempty matched targets and positive steps required")
    params = [(p, p.requires_grad) for p in model.parameters()]
    model.eval().requires_grad_(False)
    out = [model.encoder.layer[row["layer"]].output.dense for row in manifest["layers"]]
    base = torch.stack([w.bias.detach().float() for w in out])
    master = base.clone().requires_grad_()
    groups = [{"params": [master], "lr": lr}]
    if gains is not None:
        coeff = [torch.ones(w.in_features, device=base.device, requires_grad=True) for w in out]
        groups.append({"params": coeff, "lr": 10*lr})
    if factors is not None:
        if gains is not None or rank <= 0:
            raise ValueError("Use a positive rank without per-channel gain")
        generator = torch.Generator(device=base.device).manual_seed(seed)
        # Exactly zero initial update. The mask still determines the actual width.
        left = [torch.randn(rank, w.in_features, device=base.device, generator=generator)
                .div_(math.sqrt(w.in_features)).requires_grad_() for w in out]
        right = [torch.zeros(w.out_features, rank, device=base.device, requires_grad=True) for w in out]
        groups.append({"params": left+right, "lr": lr})
    optim = torch.optim.AdamW(groups, weight_decay=0.)
    rnd = random.Random(seed)
    order = []
    while len(order) < steps:
        order += rnd.sample(range(len(batches)), len(batches))
    trace = []
    hooks = []
    def correction(i):
        def hook(module, args, y):
            if factors is not None:
                z = F.linear(args[0], left[i].to(y.dtype))
                y = y + F.linear(z, right[i].to(y.dtype))
            return y + (master[i]-base[i]).to(y.dtype)
        return hook
    def multiply(i):
        def hook(module, args):
            return (args[0]*coeff[i].to(args[0].dtype),)
        return hook
    try:
        for i, linear in enumerate(out):
            hooks.append(linear.register_forward_hook(correction(i)))
            if gains is not None:
                hooks.append(linear.register_forward_pre_hook(multiply(i)))
        for step, j in enumerate(order[:steps]):
            optim.param_groups[0]["lr"] = lr * (.55 + .45*math.cos(math.pi*step/steps))
            if gains is not None:
                optim.param_groups[1]["lr"] = 10*optim.param_groups[0]["lr"]
            if factors is not None:
                optim.param_groups[1]["lr"] = optim.param_groups[0]["lr"]
            optim.zero_grad(set_to_none=True)
            y = encode(model, batches[j])
            loss = 1-(y*targets[j]).sum(-1).mean()
            if docs is not None:
                # Same mixed index for all queries. No qrels, labels or mining.
                teacher = (targets[j] @ docs.T / temperature).softmax(-1)
                student = (y @ docs.T / temperature).log_softmax(-1)
                loss = loss + .1*F.kl_div(student, teacher, reduction="batchmean")
            loss.backward()
            optim.step()
            if step % 10 == 0 or step+1 == steps:
                trace.append([step, j, loss.item()])
        if not master.isfinite().all():
            raise FloatingPointError("Nonfinite distillation bias")
        with torch.no_grad():
            for i, linear in enumerate(out):
                linear.bias.copy_(master[i])
                if gains is not None:
                    gain = coeff[i].to(linear.weight.dtype)
                    if not gain.isfinite().all():
                        raise FloatingPointError("Nonfinite gain")
                    linear.weight.mul_(gain)
                    gains[manifest["layers"][i]["layer"]] = gain.detach().cpu()
                if factors is not None:
                    a, b = (x[i].to(linear.weight.dtype) for x in (left, right))
                    if not (a.isfinite().all() and b.isfinite().all()):
                        raise FloatingPointError("Nonfinite low-rank correction")
                    linear.weight.copy_(linear.weight.float()+b.float()@a.float())
                    factors[manifest["layers"][i]["layer"]] = (a.detach().cpu(), b.detach().cpu())
    finally:
        for handle in hooks:
            handle.remove()
        for p, flag in params:
            p.requires_grad_(flag)
    extra = sum(g.numel() for g in (gains or {}).values())
    extra += sum(a.numel()+b.numel() for a,b in (factors or {}).values())
    return dict(trainable=master.numel()+extra, rank=rank if factors is not None else None,
                documents=len(docs) if docs is not None else 0,
                temperature=temperature if docs is not None else None,
                lr=lr, steps=steps, seed=seed, trace=trace,
                max_abs_update=(master-base).abs().max().item(), seconds=time.perf_counter()-start)

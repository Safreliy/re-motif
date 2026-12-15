"""Compact paired GELU channels, preserving the recipient's residual and norm."""
import torch
from torch import nn
from torch.nn import functional as F

ADAPTIVE = {"adaptive", "adaptiveblock", "project", "center", "nocenter"}
GRADIENT = ADAPTIVE | {"block", "channel", "projectfixed"}


def cls(model, hidden):
    y = F.normalize(hidden[:, 0].float(), dim=-1)
    return model.retrieval_head(y) if hasattr(model, "retrieval_head") else y


def encode(model, batch):
    return cls(model, model(**batch).last_hidden_state)


class Ridge(nn.Module):
    """Saved mosaic8.search.ridge transformation, including its runtime cost."""
    def __init__(self, path):
        import numpy as np
        super().__init__()
        with np.load(path, allow_pickle=False) as data:
            for name in ("left", "right", "bias"):
                self.register_buffer(name, torch.from_numpy(data[name]).float())

    def forward(self, y):
        return F.normalize(y + (y @ self.left) @ self.right + self.bias, dim=-1)


@torch.no_grad()
def calibrate(model, batches, width=64):
    """Exact within-group covariance of valid post-GELU activations on fit texts."""
    model.eval()
    stats = []
    hooks = []

    def capture(item):
        def hook(module, args):
            a = args[0].detach().float().flatten(0, 1)
            a = (a * mask).view(a.size(0), -1, width).transpose(0, 1)
            item["sum"].add_(a.sum(1))
            item["gram"].baddbmm_(a.transpose(1, 2), a)
        return hook

    count = 0
    try:
        for layer in model.encoder.layer:
            out = layer.output.dense
            groups, rem = divmod(out.in_features, width)
            if rem:
                raise ValueError("Group width must divide each layer")
            stats.append(dict(sum=torch.zeros(groups, width, device=out.weight.device),
                              gram=torch.zeros(groups, width, width, device=out.weight.device)))
            hooks.append(out.register_forward_pre_hook(capture(stats[-1])))
        for batch in batches:
            mask = batch["attention_mask"].reshape(-1, 1).float()
            count += mask.sum()
            encode(model, batch)
    finally:
        for hook in hooks:
            hook.remove()
    if not int(count):
        raise ValueError("Empty calibration set")
    for item in stats:
        mu = item.pop("sum") / count
        item["mean"] = mu.flatten()
        item["cov"] = item.pop("gram") / count - mu.unsqueeze(-1) * mu.unsqueeze(1)
    return stats


@torch.enable_grad()
def sensitivity(model, batches, stats, width=64, seed=17):
    """Probe squared CLS change under channel deletion by random output projections.

    E_r [(r^T J delta)^2] = ||J delta||² for Rademacher r. Perturb all token
    positions jointly and include the mean-bias correction in the perturbation.
    No relevance labels or evaluation inputs. Parameters are never updated.
    """
    params = [(p, p.requires_grad) for p in model.parameters()]
    model.requires_grad_(False)
    generator = torch.Generator(device=stats[0]["mean"].device).manual_seed(seed)
    hooks = []

    def tap(item):
        def pre(module, args):
            a = args[0].detach()
            def collect(grad):
                change = ((a.float() - item["mean"]) * grad.float()).sum(1)
                item["channel"].add_(change.square().sum(0))
                shift = grad.float().sum(1)
                item["cross"].add_((change * shift).sum(0))
                item["shift"].add_(shift.square().sum(0))
                joint = change.view(change.size(0), -1, width).sum(2)
                item["block"].add_(joint.square().sum(0))
            args[0].register_hook(collect)
        return pre

    try:
        hooks.append(model.embeddings.register_forward_hook(lambda m, a, out: out.requires_grad_(True)))
        for layer, item in zip(model.encoder.layer, stats):
            item["channel"] = torch.zeros_like(item["mean"])
            item["cross"] = torch.zeros_like(item["mean"])
            item["shift"] = torch.zeros_like(item["mean"])
            item["block"] = torch.zeros_like(item["mean"][::width])
            hooks.append(layer.output.dense.register_forward_pre_hook(tap(item)))
        for batch in batches:
            y = encode(model, batch)
            r = torch.empty_like(y).bernoulli_(.5, generator=generator).mul_(2).sub_(1)
            (y*r).sum().backward()
        if not torch.stack([s["channel"].sum() for s in stats]).isfinite().all():
            raise FloatingPointError("Nonfinite saliency")
        for s in stats:
            # Per-channel least squares. Fit a new mean mu+d minimizing
            # sum_b(change_bc - d_c * shift_bc)^2 with 10% relative damping.
            d = s["cross"] / (1.1 * s["shift"]).clamp_min(1e-20)
            s["center"] = s["mean"] + d
            s["project"] = (s["channel"] - 2*d*s["cross"] + d.square()*s["shift"]).clamp_min(0.)
    finally:
        for hook in hooks:
            hook.remove()
        for p, flag in params:
            p.requires_grad_(flag)


def allocate(stats, layers, amount, unit=256, kind="channel"):
    """Buy the cheapest bundles across layers. Retain at least 25% in each."""
    result = dict.fromkeys(layers, 0)
    costs = []
    for i in layers:
        item = stats[i]
        score = item[kind]
        n = item["mean"].numel()
        chunk = unit // (n // score.numel())
        if n % unit or score.numel() % chunk:
            raise ValueError("Allocation unit must align with the group")
        totals = score.sort().values.reshape(-1, chunk).sum(1).tolist()
        costs.extend((t, i) for t in totals[:3*len(totals)//4])
    target = round(sum(stats[i]["mean"].numel() for i in layers) * amount / unit)
    if not 0 < target <= len(costs):
        raise ValueError("Budget exceeds allowed range")
    for _, i in sorted(costs)[:target]:
        result[i] += unit
    return result


@torch.no_grad()
def prune(model, stats, drop=0.125, mode="function", width=64, seed=17, layers=None):
    """Mutate a dense model. Allocate equal or sensitivity-weighted layer budgets."""
    if mode not in GRADIENT | {"function", "magnitude", "random", "variance", "raw", "varianceraw"}:
        raise ValueError(mode)
    manifest = dict(mode=mode, drop=drop, width=width, seed=seed, layers=[])
    gen = torch.Generator().manual_seed(seed)
    if layers is None:
        layers = range(len(model.encoder.layer))
    adaptive = mode in ADAPTIVE
    kind = "block" if mode.endswith("block") else "channel"
    if mode.startswith("project"):
        kind = "project"
    if adaptive:
        counts = allocate(stats, layers, drop, kind=kind)
    for i, layer in enumerate(model.encoder.layer):
        if i not in layers:
            continue
        w1, w2 = layer.intermediate.dense, layer.output.dense
        n = w2.in_features
        groups = n // width
        k = counts[i] // width if adaptive else round(groups * drop)
        if adaptive and not k:
            continue
        if n % width or not 0 < k < groups:
            raise ValueError("Invalid drop or width")
        w = w2.weight.float()
        col2 = w.square().sum(0)
        if mode == "magnitude":
            score = col2 * w1.weight.float().square().sum(1)
        elif mode in {"variance", "varianceraw"}:
            score = col2 * stats[i]["cov"].diagonal(dim1=1, dim2=2).flatten()
        elif mode in GRADIENT:
            score = stats[i][kind]
        else:
            if mode == "random":
                score = torch.rand(groups, generator=gen).to(w.device)
            else:
                # E||W_g(a_g-mean_g)||² = trace(Cov_g W_g^T W_g)
                wg = w.T.reshape(groups, width, -1)
                score = (torch.bmm(wg, wg.transpose(1, 2)) * stats[i]["cov"]).sum((1, 2))
        order = score.argsort(stable=True)
        if order.numel() == groups:
            order = (order[:, None] * width + torch.arange(width, device=w.device)).flatten()
        gone, kept = order[:k*width].sort().values, order[k*width:].sort().values
        a = nn.Linear(w1.in_features, kept.numel(), device=w.device, dtype=w1.weight.dtype)
        b = nn.Linear(kept.numel(), w2.out_features, device=w.device, dtype=w2.weight.dtype)
        a.weight.copy_(w1.weight.index_select(0, kept))
        a.bias.copy_(w1.bias.index_select(0, kept))
        b.weight.copy_(w2.weight.index_select(1, kept))
        bias = w2.bias.float()
        if mode not in {"raw", "nocenter", "varianceraw"}:
            offset = "center" if mode in {"project", "projectfixed", "center"} else "mean"
            bias = bias + w.index_select(1, gone) @ stats[i][offset][gone]
        b.bias.copy_(bias)
        layer.intermediate.dense = a.eval()
        layer.output.dense = b.eval()
        manifest["layers"].append(dict(layer=i, before=n, after=kept.numel(), removed=gone.tolist()))
    return manifest

"""AdamW over unique physical parameters. All groups follow the XVII schedule."""
import math
import torch


def parameter_role(model, name):
    if not name.startswith("ffn."):
        return "rest"
    path = name.split(".")[1:]
    if any(k in ("gate", "local", "mod", "adapter", "locals") for k in path):
        return "local"
    if path[0] in ("G", "U", "D"):
        return "shared" if not getattr(model.ffn, "untied", False) else "private"
    return "private"


def make_optimizer(model, lr, gpu, ffn_lr=None, local_lr=None):
    rates = dict(rest=lr, private=ffn_lr, shared=ffn_lr, local=local_lr)
    if any(x is not None and (not math.isfinite(x) or x <= 0) for x in rates.values()):
        raise ValueError(rates)
    buckets = {}
    for name, p in model.named_parameters():  # tied parameters appear once
        if p.requires_grad:
            buckets.setdefault(parameter_role(model, name), []).append(p)
    groups = []
    for role, params in buckets.items():
        peak = lr if rates[role] is None else rates[role]
        groups.append(dict(params=params, role=role, lr=peak, lr_scale=peak/lr))
    return torch.optim.AdamW(groups, lr=lr, betas=(.9, .95), weight_decay=.1, fused=gpu)


def set_lr(opt, lr):
    for group in opt.param_groups:
        group["lr"] = lr * group["lr_scale"]


def group_summary(opt):
    return {g["role"]: dict(params=sum(p.numel() for p in g["params"]),
                            lr_scale=g["lr_scale"]) for g in opt.param_groups}

"""Separate routing, projection shape and mixture-order differences in BF16."""

import argparse
from contextlib import ExitStack
from functools import partial
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F

from mosaic26.e.parity import differences, load_model, set_reuse


def aligned_shared(ff, x, projected, route_ids, mixture, recipe, projection):
    """Evaluate the same two weighted terms in a fixed arithmetic order."""
    coefficients = recipe[route_ids].float() * mixture.float().unsqueeze(-1)
    first = ff.bank(projected).float()
    if projection == "reuse":
        second = first
    elif projection == "full":
        second = ff.bank(F.silu(ff.up(x))).float()
    elif projection == "sliced":
        bias = None if ff.up.bias is None else ff.up.bias[:ff.shared]
        second = ff.bank(F.silu(F.linear(x, ff.up.weight[:ff.shared], bias))).float()
    else:
        raise ValueError(f"Unknown projection: {projection}")
    combined = first * coefficients[..., 0, :, None] + second * coefficients[..., 1, :, None]
    return combined.to(projected.dtype)


def evaluate(model, xy, precision, mode, gradients=False):
    if mode.startswith("original_"):
        projection = None
        reuse = mode == "original_reuse"
    else:
        projection = mode.removeprefix("aligned_").removeprefix("repeat_")
        reuse = projection == "reuse"
    set_reuse(model, reuse)
    model.zero_grad(set_to_none=True)
    routes = []

    def observe(_module, _inputs, scores):
        scores = scores.detach().float()
        # Match the router's K exactly so ties use the same token IDs.
        ids = scores.topk(2).indices
        top = scores.topk(3).values
        routes.append((ids, top[..., 1] - top[..., 2]))

    with ExitStack() as stack:
        if projection is not None:
            stack.enter_context(patch(
                "mosaic26.e.reuse.routed_shared",
                partial(aligned_shared, projection=projection),
            ))
        for block in model.blocks:
            hook = block.ff.router.register_forward_hook(observe)
            stack.callback(hook.remove)
        with torch.set_grad_enabled(gradients):
            with torch.autocast(xy.device.type, dtype=torch.bfloat16, enabled=precision == "bf16"):
                logits, balance = model(xy[:, :-1])
                nll = F.cross_entropy(logits.flatten(0, 1).float(), xy[:, 1:].reshape(-1))
                objective = nll + 0.01 * balance
            if gradients:
                objective.backward()
    grads = {
        name: param.grad.detach().cpu().clone()
        for name, param in model.named_parameters()
        if param.grad is not None
    }
    return {
        "routes": [(ids.cpu(), margin.cpu()) for ids, margin in routes],
        "logits": logits.detach().float().cpu(),
        "nll": nll.item(),
        "objective": objective.item(),
        "gradients": grads,
    }


def compare(reference, candidate):
    layers = []
    for (ids, margins), (other_ids, _) in zip(reference["routes"], candidate["routes"], strict=True):
        order = (ids != other_ids).any(dim=-1)
        membership = (ids.sort(dim=-1).values != other_ids.sort(dim=-1).values).any(dim=-1)
        changed = margins[membership]
        layers.append({
            "tokens": ids.numel() // 2,
            "ordered_top2_changed": int(order.sum()),
            "top2_membership_changed": int(membership.sum()),
            "changed_token_margin_min": changed.min().item() if changed.numel() else None,
            "changed_token_margin_median": changed.median().item() if changed.numel() else None,
        })
    left = reference["gradients"]
    right = candidate["gradients"]
    if left.keys() != right.keys():
        raise AssertionError("Mismatched gradient parameter names")
    gradient_diff = {key: differences(value, right[key]) for key, value in left.items()}
    return {
        "routes": layers,
        "logits": differences(reference["logits"], candidate["logits"]),
        "delta_nll": candidate["nll"] - reference["nll"],
        "delta_objective": candidate["objective"] - reference["objective"],
        "gradients": gradient_diff,
    }


def inputs(path, expected, device):
    for batch, length in ((1, 32), (1, 255), (8, 64)):
        yield "synthetic", torch.randint(256, (batch, length + 1), device=device)
    if path:
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError("cal SHA does not match the fixed input")
        docs = torch.frombuffer(bytearray(raw), dtype=torch.uint8).reshape(-1, 4097)
        yield "cal_prefix", docs[:4, :257].long().to(device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--checkpoint-sha256", required=True)
    parser.add_argument("--cal", type=Path)
    parser.add_argument("--cal-sha256")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(2605)
    device = torch.device(args.device)
    model, sha = load_model(args.checkpoint, device)
    if sha != args.checkpoint_sha256:
        raise ValueError("Checkpoint SHA mismatch")
    with args.out.open("x", encoding="utf-8") as output:
        for sample, xy in inputs(args.cal, args.cal_sha256, device):
            for precision in ("fp32", "bf16"):
                original = evaluate(model, xy, precision, "original_reuse", gradients=True)
                aligned = evaluate(model, xy, precision, "aligned_reuse", gradients=True)
                for mode, reference in (
                    ("original_repeat", original),
                    ("original_reuse", aligned),
                    ("aligned_repeat_full", aligned),
                    ("aligned_repeat_sliced", aligned),
                ):
                    candidate = original if mode == "original_reuse" else evaluate(
                        model, xy, precision, mode, gradients=True,
                    )
                    row = compare(reference, candidate)
                    row.update(
                        sample=sample, batch=xy.shape[0], context=xy.shape[1] - 1,
                        precision=precision, candidate=mode, checkpoint_sha256=sha,
                        reference="original_reuse" if reference is original else "aligned_reuse",
                    )
                    print(json.dumps(row, allow_nan=False), file=output, flush=True)


if __name__ == "__main__":
    main()

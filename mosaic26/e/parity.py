"""Audit forward, parameter gradients, and distinct Tree calls at fixed weights."""

import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from mosaic26.b.model import LM


def load_model(path, device, expected_sha=None):
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if expected_sha is not None and digest != expected_sha:
        raise ValueError(f"Checkpoint SHA differs from the verified producer: {path}")
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = LM(**state["config"])
    model.load_state_dict(state["model"], strict=True)
    return model.to(device).eval(), digest


def set_reuse(model, reuse):
    for block in model.blocks:
        block.ff.reuse = reuse


def snapshot(model, tokens, reuse, bf16):
    set_reuse(model, reuse)
    model.zero_grad(set_to_none=True)
    calls = {}
    observed_inputs = {}
    strong_refs = []

    def observe(label):
        state = calls.setdefault(label, {"forward": 0, "backward": 0, "elements": 0})

        def backward(gradient):
            state["backward"] += 1

        def forward(module, inputs, output):
            state["forward"] += 1
            state["elements"] += output.numel()
            if label.endswith(".node"):
                strong_refs.append(inputs[0])
                observed_inputs.setdefault(label, []).append(id(inputs[0]))
            output.register_hook(backward)
        return forward

    with ExitStack() as stack:
        for i, block in enumerate(model.blocks):
            for name in ("up", "node"):
                module = getattr(block.ff, name, None)
                if module is not None:
                    hook = module.register_forward_hook(observe(f"layer{i}.{name}"))
                    stack.callback(hook.remove)
        with torch.autocast(tokens.device.type, dtype=torch.bfloat16, enabled=bf16):
            logits, balance = model(tokens[:, :-1])
            loss = F.cross_entropy(logits.flatten(0, 1).float(), tokens[:, 1:].reshape(-1))
            objective = loss + 0.01 * balance
        objective.backward()
    distinct_inputs = len({key for ids in observed_inputs.values() for key in ids})
    gradients = {
        key: param.grad.detach().cpu().clone()
        for key, param in model.named_parameters()
        if param.grad is not None
    }
    return logits.detach().float().cpu(), objective.item(), gradients, calls, distinct_inputs


def differences(left, right):
    delta = (left - right).float()
    scale = max(left.float().norm().item(), right.float().norm().item(), 1e-12)
    return {"max_abs": delta.abs().max().item(), "relative_l2": delta.norm().item() / scale}


def audit(model, tokens, bf16):
    shared = snapshot(model, tokens, True, bf16)
    repeat = snapshot(model, tokens, False, bf16)
    if shared[2].keys() != repeat[2].keys():
        raise AssertionError("Parameter gradient keys differ")
    gradients = {key: differences(value, repeat[2][key]) for key, value in shared[2].items()}
    # Grouping reduces sensitivity to near-zero entries while retaining
    # per-parameter errors, including the shared/stage gradient contributors.
    common = [key for key in gradients if "interlayer_bank" in key]
    if not common or any(shared[2][key].norm().item() == 0 for key in common):
        raise AssertionError("Expected live gradients in the interlayer bank")
    for label, count in shared[3].items():
        if count["forward"] != count["backward"]:
            raise AssertionError(f"Unexpected forward/backward counts: {label}")
        extra = 2 if label.endswith(".node") else 1
        if repeat[3][label]["forward"] != count["forward"] * extra:
            raise AssertionError(f"Unexpected repeat count: {label}")
        if repeat[3][label]["forward"] != repeat[3][label]["backward"]:
            raise AssertionError(f"Unexpected repeat backward count: {label}")
    node_calls = sum(item["forward"] for name, item in shared[3].items() if name.endswith(".node"))
    if shared[4] != node_calls or repeat[4] != 2 * node_calls:
        raise AssertionError("A Tree input object was reused across independent calls")
    output = differences(shared[0], repeat[0])
    objective_diff = abs(shared[1] - repeat[1])
    if not bf16:
        torch.testing.assert_close(shared[0], repeat[0], rtol=2e-4, atol=2e-5)
        for key in gradients:
            torch.testing.assert_close(shared[2][key], repeat[2][key], rtol=5e-4, atol=2e-6,
                                       msg=f"FP32 gradient mismatch: {key}")
    return {
        "dtype": "bf16" if bf16 else "fp32",
        "batch": tokens.shape[0],
        "context": tokens.shape[1] - 1,
        "output": output,
        "objective_abs_delta": objective_diff,
        "gradients": gradients,
        "counts": {"reuse": shared[3], "repeat": repeat[3]},
        "distinct_node_inputs": {"reuse": shared[4], "repeat": repeat[4]},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--checkpoint-sha256")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(2605)
    device = torch.device(args.device)
    model, sha = load_model(args.checkpoint, device)
    if args.checkpoint_sha256 and sha != args.checkpoint_sha256:
        raise ValueError(f"Checkpoint SHA mismatch: {sha}")
    with args.out.open("x", encoding="utf-8") as output:
        for batch, length in ((1, 32), (1, 255), (8, 64)):
            tokens = torch.randint(256, (batch, length + 1), device=device)
            for bf16 in (False, True):
                result = audit(model, tokens, bf16)
                result["checkpoint_sha256"] = sha
                print(json.dumps(result, allow_nan=False), file=output, flush=True)


if __name__ == "__main__":
    main()

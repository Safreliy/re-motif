"""Compare outputs, input gradients, cached decode and approximations."""

import argparse
from contextlib import nullcontext
import json
from pathlib import Path

import torch

from lm_models import WIDTH, build_model
from experiments.inference.shared8 import DecodeStep, PackedShared8


def autocast(device, precision):
    if precision == "bf16":
        return torch.autocast(device.type, dtype=torch.bfloat16)
    return nullcontext()


def load_model(device, precision, seed, checkpoint=None):
    torch.manual_seed(seed)
    model = build_model("motif_small", 256, 256)
    dtype = torch.float64 if precision == "fp64" else torch.float32
    if checkpoint is None:
        # The initializer sets basis biases to zero. Exercise nonzero biases too.
        with torch.no_grad():
            model.basis.bias.normal_(std=0.1)
    else:
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(payload.get("state", payload))
    return model.to(device=device, dtype=dtype).eval().requires_grad_(False)


def hidden_forward(model, hidden):
    x = hidden
    for layer, block in enumerate(model.blocks):
        x = block(x, model.basis, layer)
    return model.norm(x)


def error(actual, reference):
    expected = reference.detach().to(torch.float64)
    delta = actual.detach().to(torch.float64) - expected
    return {
        "max_abs": delta.abs().max().item(),
        "rms": delta.square().mean().sqrt().item(),
        "relative_l2": (delta.norm() / expected.norm().clamp_min(1e-30)).item(),
    }


def check(device, seed, checkpoint):
    records = []
    for precision, atol, rtol in (("fp64", 2e-12, 2e-12), ("fp32", 8e-6, 8e-6), ("bf16", 0.04, 0.03)):
        model = load_model(device, precision, seed, checkpoint)
        dtype = torch.bfloat16 if precision == "bf16" else model.tokens.weight.dtype
        for layout in ("original", "unequal"):
            if layout == "unequal":
                # Missing types and multiplicities 1, 2, 3, 4, 5 in one layer.
                model.basis.layout[0] = torch.tensor([0, 1, 1, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 4, 5], device=device)
            variants = {s: PackedShared8(model, s, dtype) for s in ("slots", "grouped")}
            for batch, length in ((1, 1), (2, 13), (1, 256)):
                tokens = torch.randint(256, (batch, length), device=device)
                with torch.no_grad(), autocast(device, precision):
                    reference = model(tokens)
                    ref_decode = DecodeStep(model, tokens[:, :-1])(tokens[:, -1:]) if length > 1 else None
                    if ref_decode is not None:
                        torch.testing.assert_close(ref_decode, reference[:, -1:], atol=atol, rtol=rtol)
                    for name, candidate in variants.items():
                        output = candidate(tokens)
                        torch.testing.assert_close(output, reference, atol=atol, rtol=rtol)
                        record = {"precision": precision, "layout": layout, "strategy": name,
                                  "batch": batch, "length": length, "logits": error(output, reference)}
                        if ref_decode is not None:
                            decoded = DecodeStep(candidate, tokens[:, :-1])(tokens[:, -1:])
                            torch.testing.assert_close(decoded, ref_decode, atol=atol, rtol=rtol)
                            torch.testing.assert_close(decoded, output[:, -1:], atol=atol, rtol=rtol)
                            record["cached_logits"] = error(decoded, ref_decode)
                        records.append(record)
            # Compare input gradients through all eight blocks using the same cotangent.
            hidden = torch.randn(2, 13, WIDTH, device=device, dtype=model.tokens.weight.dtype, requires_grad=True)
            cotangent = torch.randn_like(hidden)
            with autocast(device, precision):
                ref_hidden = hidden_forward(model, hidden)
                ref_grad, = torch.autograd.grad(ref_hidden, hidden, cotangent)
                for name, candidate in variants.items():
                    candidate_hidden = hidden_forward(candidate.model, hidden)
                    grad, = torch.autograd.grad(candidate_hidden, hidden, cotangent)
                    torch.testing.assert_close(grad, ref_grad, atol=atol, rtol=rtol)
                    records.append({"precision": precision, "layout": layout, "strategy": name,
                                    "batch": 2, "length": 13, "hidden_input_gradient": error(grad, ref_grad)})

    model = load_model(device, "fp32", seed, checkpoint)
    tokens = torch.randint(256, (2, 256), device=device)
    approximations = []
    with torch.inference_mode():
        logits = model(tokens)
        for name in ("drop_last", "linear_last", "int8_weight"):
            approx = PackedShared8(model, approximation=name)(tokens)
            approximations.append({"strategy": name, "logits": error(approx, logits),
                                   "argmax_agreement": (approx.argmax(-1) == logits.argmax(-1)).float().mean().item()})
    return {
        "schema": 1, "device": str(device), "torch": torch.__version__, "threads": torch.get_num_threads(),
        "seed": seed, "weights": "checkpoint" if checkpoint else "synthetic_nonzero_bias",
        "exact": records, "approximations": approximations,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    if torch.device(args.device).type == "cuda":
        # Keep FP32 checks distinct from TF32 shape-dependent rounding.
        torch.backends.cuda.matmul.fp32_precision = "ieee"
    result = check(torch.device(args.device), args.seed, args.checkpoint)
    payload = json.dumps(result, indent=2) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(payload, encoding="utf-8")
    else:
        print(payload, end="")


if __name__ == "__main__":
    main()

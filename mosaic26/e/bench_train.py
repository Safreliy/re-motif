"""Time forward and backward on fixed weights and inputs, without optimizer."""

import argparse
import gc
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from mosaic26.e.bench import capture, measure
from mosaic26.e.parity import load_model, set_reuse


def training_call(model, tokens, bf16):
    def run():
        model.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
            logits, balance = model(tokens[:, :-1])
            loss = F.cross_entropy(logits.flatten(0, 1).float(), tokens[:, 1:].reshape(-1))
            objective = loss + 0.01 * balance
        objective.backward()
        return objective.detach()
    return run


def gradients(model):
    return {name: p.grad.detach().clone() for name, p in model.named_parameters()
            if p.grad is not None}


def compare(model, reference, exact_precision):
    if set(reference) != {key for key, p in model.named_parameters() if p.grad is not None}:
        raise AssertionError("CUDA Graph and eager have different gradient keys")
    maximum_abs = maximum_relative = total_delta = total_reference = 0.0
    worst_parameter = None
    for key, p in model.named_parameters():
        if key in reference:
            actual = p.grad.float()
            expected = reference[key].float()
            if exact_precision:
                torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-4, msg=key)
            delta = actual - expected
            delta_norm = delta.norm().item()
            reference_norm = expected.norm().item()
            relative = delta_norm / max(reference_norm, actual.norm().item(), 1e-12)
            if relative > maximum_relative:
                maximum_relative = relative
                worst_parameter = key
            maximum_abs = max(maximum_abs, delta.abs().max().item())
            total_delta += delta_norm ** 2
            total_reference += reference_norm ** 2
    return {
        "max_abs": maximum_abs,
        "relative_l2": (total_delta / max(total_reference, 1e-24)) ** 0.5,
        "max_parameter_relative_l2": maximum_relative,
        "worst_parameter": worst_parameter,
    }


def benchmark(args, emit):
    stream = torch.cuda.Stream()
    original = torch.cuda.current_stream()
    stream.wait_stream(original)
    with torch.cuda.stream(stream):
        benchmark_stream(args, emit, stream)
    original.wait_stream(stream)


def benchmark_stream(args, emit, stream):
    device = torch.device("cuda")
    model, sha = load_model(args.checkpoint, device)
    if args.checkpoint_sha256 and sha != args.checkpoint_sha256:
        raise ValueError(f"Checkpoint SHA mismatch: {sha}")
    model.train()
    for batch in args.batch:
        rng = torch.Generator(device=device).manual_seed(2605 + batch)
        tokens = torch.randint(256, (batch, args.context + 1), generator=rng, device=device)
        for bf16 in (True, False):
            for reuse in (True, False):
                set_reuse(model, reuse)
                run = training_call(model, tokens, bf16)
                meta = {
                    "checkpoint_sha256": sha,
                    "batch": batch,
                    "context": args.context,
                    "precision": "bf16" if bf16 else "fp32",
                    "scope": "forward_backward",
                    "reuse": reuse,
                }
                count = batch * args.context
                emit(**meta, backend="eager", **measure(run, count, args.repeats))
                reference_loss = run().clone()
                reference_grad = gradients(model)
                second_loss = run()
                torch.testing.assert_close(second_loss, reference_loss, atol=2e-6, rtol=2e-4)
                eager_delta = compare(model, reference_grad, exact_precision=not bf16)
                graph, objective = capture(run, stream=stream)
                torch.testing.assert_close(objective, reference_loss, atol=2e-6, rtol=2e-4)
                delta = compare(model, reference_grad, exact_precision=not bf16)
                del reference_grad, reference_loss
                emit(**meta, backend="graph", gradient_delta=delta, eager_gradient_drift=eager_delta,
                     **measure(graph.replay, count, args.repeats))
                model.zero_grad(set_to_none=True)
                del graph, objective
                gc.collect()
                torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--checkpoint-sha256")
    parser.add_argument("--batch", type=int, nargs="+", default=[1, 8])
    parser.add_argument("--context", type=int, default=256)
    parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    with args.out.open("x", encoding="utf-8") as output:
        def emit(**row):
            print(json.dumps(row, allow_nan=False), file=output, flush=True)

        benchmark(args, emit)


if __name__ == "__main__":
    main()

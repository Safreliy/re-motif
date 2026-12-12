"""Measure full-model prefill and one KV-cached decode step."""

import argparse
from functools import partial
import json
from pathlib import Path
import platform
from statistics import median
from time import perf_counter

import torch

from experiments.inference.check import load_model
from experiments.inference.shared8 import DecodeStep, PackedShared8
from lm_models import build_model


def capture_graph(fn, tokens, device, warmup):
    """Capture one static input shape and validate eager/replay on two inputs."""
    with torch.cuda.device(device):
        side_stream = torch.cuda.Stream(device=device)
        side_stream.wait_stream(torch.cuda.current_stream(device))
        torch.cuda.synchronize(device)
        start = perf_counter()
        with torch.cuda.stream(side_stream):
            for _ in range(warmup):
                fn()
        torch.cuda.synchronize(device)
        warmup_ms = (perf_counter() - start) * 1000

        before = torch.cuda.memory_allocated(device)
        start = perf_counter()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=side_stream):
            output = fn()
        torch.cuda.synchronize(device)
        capture_ms = (perf_counter() - start) * 1000
        allocated_delta = torch.cuda.memory_allocated(device) - before

        def replay():
            graph.replay()
            return output

        atol, rtol = (0.015625, 0.01) if output.dtype == torch.bfloat16 else (1e-5, 1e-5)
        last_token = tokens[:, -1:].clone()
        max_errors = []
        for last in (last_token, (last_token + 1) % 256):
            tokens[:, -1:].copy_(last)
            expected = fn().float()
            actual = replay().float()
            torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
            max_errors.append((actual - expected).abs().max().item())
        tokens[:, -1:].copy_(last_token)
        return replay, {
            "capture_warmup_ms": warmup_ms,
            "capture_and_sync_ms": capture_ms,
            "capture_allocated_delta_bytes": allocated_delta,
            "replay_check": {"atol": atol, "rtol": rtol, "max_abs_initial": max_errors[0],
                             "max_abs_last_token_changed": max_errors[1]},
        }


@torch.inference_mode()
def benchmark(args):
    device = torch.device(args.device)
    dtype = torch.bfloat16 if args.precision == "bf16" else torch.float32
    cuda = device.type == "cuda"

    def synchronize():
        if cuda:
            torch.cuda.synchronize(device)

    def prepare(model, strategy):
        synchronize()
        start = perf_counter()
        prepared = PackedShared8(model, strategy)
        synchronize()
        return prepared, (perf_counter() - start) * 1000

    shared = load_model(device, "fp32", args.seed, args.checkpoint).to(dtype=dtype)
    torch.manual_seed(args.seed)
    dense = build_model("dense", 256, 256).to(device=device, dtype=dtype).eval().requires_grad_(False)
    slots, slots_ms = prepare(shared, "slots")
    grouped, grouped_ms = prepare(shared, "grouped")
    models = {"shared8": shared, "packed_slots": slots, "packed_grouped": grouped, "dense": dense}
    metadata = {}
    for name, model in models.items():
        internal = model.model if isinstance(model, PackedShared8) else model
        basis = internal.basis
        metadata[name] = {
            "parameters_in_source_model": sum(p.numel() for p in (dense if name == "dense" else shared).parameters()),
            "basis_values_resident": 0 if basis is None else sum(t.numel() for t in (*basis.parameters(), *basis.buffers()) if t.is_floating_point()),
            "static_pack_ms": {"packed_slots": slots_ms, "packed_grouped": grouped_ms}.get(name),
        }

    rows = []
    for batch in args.batch:
        tokens = torch.randint(256, (batch, args.context), device=device)
        for mode in ("prefill", "decode"):
            if mode == "decode":
                eager = {name: partial(DecodeStep(model, tokens[:, :-1]), tokens[:, -1:])
                         for name, model in models.items()}
            else:
                eager = {name: partial(model, tokens) for name, model in models.items()}
            calls = {(name, "eager"): fn for name, fn in eager.items()}
            graph_setup = {}
            if args.cuda_graphs:
                for name, fn in eager.items():
                    replay, setup = capture_graph(fn, tokens, device, args.warmup)
                    key = (name, "cuda_graph")
                    calls[key], graph_setup[key] = replay, setup

            names = tuple(calls)
            samples = {name: [] for name in names}
            peak_delta = {name: [] for name in names}
            warmup_ms = {}
            for name, call in calls.items():
                synchronize()
                start = perf_counter()
                for _ in range(args.warmup):
                    call()
                synchronize()
                warmup_ms[name] = (perf_counter() - start) * 1000

            for round_index in range(args.samples):
                offset = round_index % len(names)
                for name in names[offset:] + names[:offset]:
                    synchronize()
                    if cuda:
                        before = torch.cuda.memory_allocated(device)
                        torch.cuda.reset_peak_memory_stats(device)
                    start = perf_counter()
                    for _ in range(args.inner):
                        calls[name]()
                    synchronize()
                    samples[name].append((perf_counter() - start) * 1000 / args.inner)
                    if cuda:
                        peak_delta[name].append(torch.cuda.max_memory_allocated(device) - before)

            for key in names:
                name, execution = key
                center = median(samples[key])
                input_tokens = batch * (args.context if mode == "prefill" else 1)
                rows.append({
                    "case": mode, "batch": batch, "context": args.context, "model": name,
                    "execution": execution,
                    "ms_per_call_samples": samples[key], "ms_per_call_median": center,
                    "model_input_tokens_per_second": input_tokens * 1000 / center,
                    "warmup_ms_total": warmup_ms[key],
                    "peak_cuda_allocated_delta_bytes": peak_delta[key] or None,
                    "cuda_graph_setup": graph_setup.get(key),
                })
            # Release graphs and their private memory pools before changing shape.
            del call, calls
            if args.cuda_graphs:
                del replay

    return {
        "schema": 1, "torch": torch.__version__, "python": platform.python_version(),
        "platform": platform.platform(), "device": str(device), "processor": args.processor or (
            torch.cuda.get_device_name(device) if cuda else platform.processor()),
        "torch_cuda": torch.version.cuda, "precision": args.precision, "threads": args.threads,
        "seed": args.seed, "weights": "shared_checkpoint_dense_synthetic" if args.checkpoint else "synthetic_nonzero_bias",
        "inner": args.inner, "warmup_calls": args.warmup, "samples": args.samples,
        "model_metadata": metadata, "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--precision", choices=("fp32", "bf16"), default="fp32")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--context", type=int, default=256)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--samples", type=int, default=7)
    parser.add_argument("--inner", type=int, default=12)
    parser.add_argument("--processor", help="CPU model name for the result metadata")
    parser.add_argument("--cuda-graphs", action="store_true", help="Measure and check CUDA Graph replay alongside eager")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if not 2 <= args.context <= 256 or min(*args.batch, args.warmup, args.samples, args.inner, args.threads) < 1:
        parser.error("context must be 2–256 and batches, warmup, sample counts and threads must be positive")
    cuda = torch.device(args.device).type == "cuda"
    if args.cuda_graphs and not cuda:
        parser.error("--cuda-graphs requires --device cuda")
    torch.set_num_threads(args.threads)
    if cuda:
        torch.backends.cuda.matmul.fp32_precision = "ieee"
    payload = json.dumps(benchmark(args), indent=2) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(payload, encoding="utf-8")
    else:
        print(payload, end="")


if __name__ == "__main__":
    main()

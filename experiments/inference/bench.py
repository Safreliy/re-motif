"""Measure eager full-model prefill and one KV-cached decode step."""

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
                calls = {name: partial(DecodeStep(model, tokens[:, :-1]), tokens[:, -1:])
                         for name, model in models.items()}
            else:
                calls = {name: partial(model, tokens) for name, model in models.items()}

            names = tuple(calls)
            samples = {name: [] for name in names}
            peak_delta = {name: [] for name in names}
            warmup_ms = {}
            for name, fn in calls.items():
                synchronize()
                start = perf_counter()
                for _ in range(args.warmup):
                    fn()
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

            for name in names:
                center = median(samples[name])
                input_tokens = batch * (args.context if mode == "prefill" else 1)
                rows.append({
                    "case": mode, "batch": batch, "context": args.context, "model": name,
                    "ms_per_call_samples": samples[name], "ms_per_call_median": center,
                    "model_input_tokens_per_second": input_tokens * 1000 / center,
                    "warmup_ms_total": warmup_ms[name],
                    "peak_cuda_allocated_delta_bytes": peak_delta[name] or None,
                })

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
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if not 2 <= args.context <= 256 or min(*args.batch, args.warmup, args.samples, args.inner, args.threads) < 1:
        parser.error("context must be 2–256 and batches, warmup, sample counts and threads must be positive")
    torch.set_num_threads(args.threads)
    if torch.device(args.device).type == "cuda":
        torch.backends.cuda.matmul.fp32_precision = "ieee"
    payload = json.dumps(benchmark(args), indent=2) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(payload, encoding="utf-8")
    else:
        print(payload, end="")


if __name__ == "__main__":
    main()

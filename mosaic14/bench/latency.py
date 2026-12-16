"""Prefill and cached decode timings for fixed batches of token IDs."""

from contextlib import nullcontext
from statistics import median
from time import perf_counter

import torch

from .kv import KVCache, forward_cached


@torch.inference_mode()
def verify_cache(model, prompt, continuation, *, atol, rtol):
    """Compare prefill and every cached decode step with the full model."""
    _validate_inputs(prompt, continuation)
    prefix = prompt.size(1)
    ids = torch.cat((prompt, continuation), dim=1)
    cache = KVCache(model, ids.size(1))
    expected = model(prompt)
    actual = forward_cached(model, prompt, cache)
    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
    prefill_error = (actual.float() - expected.float()).abs().max().item()
    decode_error = 0.0
    reference = model(ids)
    for step in range(prefix, ids.size(1)):
        actual = forward_cached(model, ids[:, step:step + 1], cache)
        expected = reference[:, step:step + 1]
        torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol, msg=(
            lambda detail: f"KV parity at position {step}: {detail}"
        ))
        decode_error = max(decode_error, (actual.float() - expected.float()).abs().max().item())
    return {"prefill_max_abs_error": prefill_error, "decode_max_abs_error": decode_error,
            "atol": atol, "rtol": rtol}


def _validate_inputs(prompt, continuation):
    if (prompt.ndim != 2 or continuation.ndim != 2 or
            min(*prompt.shape, *continuation.shape) < 1 or
            prompt.size(0) != continuation.size(0) or prompt.device != continuation.device):
        raise ValueError("prompt and continuation need nonempty [batch, time] on the same device")


def _measure(operation, setup, device, warmup, repeats):
    cuda = device.type == "cuda"
    context = torch.cuda.device(device) if cuda else nullcontext()
    with context:
        for _ in range(warmup):
            setup()
            operation()

        samples = []
        if cuda:
            torch.cuda.synchronize(device)
            starts = [torch.cuda.Event(enable_timing=True) for _ in range(repeats)]
            ends = [torch.cuda.Event(enable_timing=True) for _ in range(repeats)]
            # Initialize events before recording allocator peaks or timed work.
            for event in starts + ends:
                event.record()
            torch.cuda.synchronize(device)
            baseline = torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
            for start, end in zip(starts, ends):
                setup()
                start.record()
                operation()
                end.record()
            torch.cuda.synchronize(device)
            samples = [start.elapsed_time(end) for start, end in zip(starts, ends)]
            peak = torch.cuda.max_memory_allocated(device)
            reserved = torch.cuda.max_memory_reserved(device)
        else:
            baseline = peak = reserved = None
            for _ in range(repeats):
                setup()
                start_time = perf_counter()
                operation()
                samples.append((perf_counter() - start_time) * 1000)

    return {"samples_ms": samples, "median_ms": median(samples),
            "baseline_allocated_bytes": baseline, "peak_allocated_bytes": peak,
            "peak_reserved_bytes": reserved,
            "peak_increment_bytes": peak - baseline if cuda else None}


@torch.inference_mode()
def benchmark(model, prompt, continuation, *, warmup=5, repeats=20):
    """Time prefill with cache writes and a replayed KV decode trajectory.

    Prefill returns only the last-position logits as needed for generation.
    Decode times the full continuation with one forward per token and a growing
    cache. Each trial reuses the same populated prefix. IDs are teacher forced.
    """
    _validate_inputs(prompt, continuation)
    if warmup < 1 or repeats < 1:
        raise ValueError("warmup and repeats must both be positive")
    device = prompt.device
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("benchmark supports CPU and CUDA")
    batch, prefix = prompt.shape
    steps = continuation.size(1)
    decode_ids = continuation.split(1, dim=1)
    cache = KVCache(model, prefix + steps)

    def prefill():
        forward_cached(model, prompt, cache, last_only=True)

    def decode():
        for token in decode_ids:
            forward_cached(model, token, cache, last_only=True)

    prefill_stats = _measure(prefill, cache.rewind, device, warmup, repeats)
    cache.rewind(prefix)
    decode_stats = _measure(decode, lambda: cache.rewind(prefix), device, warmup, repeats)
    prefill_stats["tokens_per_second"] = batch * prefix * 1000 / prefill_stats["median_ms"]
    decode_stats["ms_per_step"] = decode_stats["median_ms"] / steps
    decode_stats["tokens_per_second"] = batch * steps * 1000 / decode_stats["median_ms"]
    return {
        "batch": batch, "prompt_tokens": prefix, "decode_tokens": steps,
        "warmup": warmup, "repeats": repeats, "kv_allocated_bytes": cache.nbytes,
        "clock": "cuda_events" if device.type == "cuda" else "perf_counter",
        "device": str(device), "prefill": prefill_stats, "decode": decode_stats,
    }

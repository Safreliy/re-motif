from __future__ import annotations

from typing import Any
import time


def count_params_torch(model: Any) -> dict[str, int]:
    total = sum(int(p.numel()) for p in model.parameters())
    trainable = sum(int(p.numel()) for p in model.parameters() if p.requires_grad)
    buffers = sum(int(b.numel()) for b in model.buffers())
    return {"total_params": total, "trainable_params": trainable, "buffer_params": buffers}


def measure_forward_cost_torch(model: Any, batch: Any, *, device: str | None = None, iters: int = 20) -> dict[str, Any]:
    import torch

    model.eval()
    if device is not None:
        model = model.to(device)
    # warmup
    with torch.no_grad():
        for _ in range(min(5, iters)):
            _ = model(batch) if not isinstance(batch, dict) else model(**batch)
    if device is not None and str(device).startswith("cuda"):
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(iters):
            _ = model(batch) if not isinstance(batch, dict) else model(**batch)
    if device is not None and str(device).startswith("cuda"):
        torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / max(iters, 1)
    return {"forward_s_per_batch": dt, "iters": iters, "device": device}


def static_hidden_budget(*, K: int = 8, R: int = 64, q: int = 3, m: int = 32, p: int = 4, s: int = 4) -> dict[str, int]:
    # proposal arithmetic
    p_core = (q - 1) * m * m + q * m
    p_boundary = 2 * q * m * p
    shared = K * p_core + R * (p_boundary + q * s)
    independent = R * p_core + R * (p_boundary + q * s)
    boundary_init = 2 * q * m * p + q * s
    return {
        "P_core": p_core,
        "P_boundary_per_occurrence": p_boundary,
        "shared_hidden_total": shared,
        "independent_hidden_total": independent,
        "boundary_init_params": boundary_init,
        "shared_prior_plus_adapted_no_external": K * p_core + boundary_init + R * (p_boundary + q * s),
    }

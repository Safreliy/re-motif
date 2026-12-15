"""Device-resident tokens -> normalized CLS. No tokenization, transfers or ANN."""
import ctypes
import hashlib
import math
import time
from functools import lru_cache
import torch
from .compact import encode


def inventory(model):
    sd = model.state_dict()
    def nbytes(t):
        return t.numel() * t.element_size()
    return dict(state_bytes=sum(map(nbytes, sd.values())),
                ffn_linear_bytes=sum(nbytes(v) for k, v in sd.items()
                                     if ".attention." not in k and
                                     (".intermediate.dense." in k or ".output.dense." in k)),
                parameter_count=sum(p.numel() for p in model.parameters()))


@lru_cache(maxsize=1)
def energy_reader():
    """Single-GPU host. NVML cumulative board millijoules, no idle subtraction."""
    try:
        lib = ctypes.CDLL("nvml.dll" if hasattr(ctypes, "windll") else "libnvidia-ml.so.1")
        device = ctypes.c_void_p()
        count = ctypes.c_uint()
        if (lib.nvmlInit_v2() or lib.nvmlDeviceGetCount_v2(ctypes.byref(count))
                or count.value != 1 or lib.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(device))):
            return lambda: None
        def read():
            mj = ctypes.c_ulonglong()
            if lib.nvmlDeviceGetTotalEnergyConsumption(device, ctypes.byref(mj)) == 0:
                return mj.value
        return read
    except (AttributeError, OSError):
        return lambda: None


@torch.inference_mode()
def bench(model, batches, warmup=8, repeats=60, encode_fn=encode, steady=0):
    """One shape per call. Synchronized wall latency and separately pipelined throughput."""
    model.eval()
    sizes = {tuple(x["input_ids"].shape) for x in batches}
    if len(sizes) != 1:
        raise ValueError("Use fixed shapes for benchmark")
    b, length = sizes.pop()
    digest = hashlib.sha256()
    active = []
    for x in batches[:repeats]:
        for key in sorted(x):
            digest.update(x[key].cpu().contiguous().numpy().tobytes())
        active.extend(x["attention_mask"].sum(dim=-1).tolist())
    def run(i):
        return encode_fn(model, batches[i % len(batches)])
    energy = energy_reader()
    for i in range(warmup):
        run(i)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    latency = []
    for i in range(repeats):
        t = time.perf_counter()
        run(i)
        torch.cuda.synchronize()
        latency.append((time.perf_counter() - t) * 1000)
    def pct(p):
        return sorted(latency)[math.ceil(repeats * p) - 1]
    t0 = time.time()
    e = energy()
    start = time.perf_counter()
    n = 0
    while True:
        for i in range(repeats):
            run(i)
        torch.cuda.synchronize()
        n += repeats
        if time.perf_counter() - start >= steady:
            break
    elapsed = time.perf_counter() - start
    end = energy()
    t1 = time.time()
    joules = (end-e)/(b*n) if end and e and end > e else None
    return dict(batch=b, length=length, repeats=repeats, warmup=warmup,
                tokens_sha256=digest.hexdigest(), distinct_batches=min(repeats, len(batches)),
                unpadded_min=min(active), unpadded_max=max(active), unpadded_mean=sum(active)/len(active),
                p50_ms=pct(.5), p95_ms=pct(.95), latency_ms=latency,
                queries_per_s=b*n/elapsed, throughput_s=elapsed, throughput_steps=n,
                start_unix=t0, end_unix=t1, board_J_1k=joules,
                energy_source="nvmlDeviceGetTotalEnergyConsumption" if joules is not None else None,
                board_start_mJ=e, board_end_mJ=end,
                live_bytes=base, peak_alloc_bytes=torch.cuda.max_memory_allocated(),
                peak_reserved_bytes=torch.cuda.max_memory_reserved(), **inventory(model))

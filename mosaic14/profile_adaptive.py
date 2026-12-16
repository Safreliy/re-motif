"""Measure sparse FFN execution only. End-to-end KV results belong in bench/."""
import argparse
import json
from contextlib import nullcontext
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

if __package__:
    from .model import Model, Config
else:
    from model import Model, Config


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def timed(fn, device, n):
    sync(device)
    start = perf_counter()
    for _ in range(n):
        fn()
    sync(device)
    return (perf_counter()-start)*1e6/n


def measure(fns, device, repeats, inner):
    for fn in fns.values():
        for _ in range(8):
            fn()
    times = {key: [] for key in fns}
    keys = list(fns)
    for r in range(repeats):
        for key in keys[::1 if r % 2 == 0 else -1]:
            times[key].append(timed(fns[key], device, inner))
    return dict(raw_us=times, median_us={k: median(v) for k,v in times.items()})


@torch.no_grad()
def run(net, repeats=12, inner=10, amp=True):
    source = net.eval().ffn
    dev = source.bank.up.device
    graph = source.graph()
    sync(dev)
    start = perf_counter()
    packed = source.pack()
    sync(dev)
    pack_ms = 1000*(perf_counter()-start)
    bank_bytes = sum(v.nbytes for v in source.bank.parameters())
    copies = sum(v.nbytes for v in packed.buffers())
    result = dict(graph=graph, torch=str(torch.__version__), device=str(dev),
                  gpu=torch.cuda.get_device_name(dev) if dev.type == "cuda" else None,
                  bf16_autocast=amp, repeats=repeats, inner=inner, pack_ms=pack_ms,
                  bank_bytes=bank_bytes, packed_bytes=copies, extra_vs_bank=copies-bank_bytes,
                  both_bytes=bank_bytes+copies+graph["graph_bytes"], cases=[])
    # Use an isolated module for the mutating training-side probe.
    from copy import deepcopy
    router = deepcopy(source)
    layers = len(source.routes)
    with torch.autocast(dev.type, dtype=torch.bfloat16, cache_enabled=False) if amp else nullcontext():
        for b, t in [(1,1),(16,1),(1,net.cfg.seq),(16,net.cfg.seq)]:
            x = torch.randn(b,t,net.cfg.d,device=dev)

            def stack(module):
                return [module(x, i) for i in range(layers)]

            y, z = stack(source), stack(packed)
            error = max(float((a-bb).abs().max()) for a,bb in zip(y,z))
            for a,bb in zip(y,z):
                torch.testing.assert_close(a,bb)
            del y,z
            pair = measure(dict(indexed=lambda: stack(source), packed=lambda: stack(packed)),
                           dev, repeats, inner)
            result["cases"].append(dict(batch=b, length=t, max_abs=error, **pair))
        x = torch.randn(32,net.cfg.seq,net.cfg.d,device=dev)

        def probe():
            for layer in range(layers):
                router._observe(x, layer)
            router._choose()

        result["probe"] = measure(dict(observe_and_choose=probe), dev, repeats, inner)
        result["probe"]["us_per_active_step"] = (
            result["probe"]["median_us"]["observe_and_choose"]/source.interval)
        result["probe"]["positions"] = len(x.flatten(0,1)[::max(1,(x.size(0)*x.size(1)+63)//64)])
    assert source.graph() == graph
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ckpt", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--fp32", action="store_true")
    parser.add_argument("--repeats", type=int, default=12)
    parser.add_argument("--inner", type=int, default=10)
    args = parser.parse_args()
    torch.manual_seed(223)
    if args.ckpt:
        state = torch.load(args.ckpt, map_location="cpu", weights_only=True)
        net = Model(Config(**dict(state["config"]["model"], seed=state["config"]["seed"])))
        net.load_state_dict(state["model"])
    else:
        net = Model(Config(kind="adaptive",stage_skip=True,stage_scale="dense",
                           options=dict(mode="slow")))
    report = run(net.to(args.device), args.repeats, args.inner, not args.fp32)
    report["weights"] = "random_seed223" if not args.ckpt else args.ckpt.name
    with args.out.open("x", encoding="utf8") as f:
        json.dump(report, f, ensure_ascii=False, allow_nan=False, indent=2)

"""Matched synthetic training-step benchmark without corpus or test access."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from experiments.hoisted_shared8 import HoistedShared8
from lm_models import build_model


def timed_run(name, args, inputs, labels):
    device = inputs.device
    use_cuda = device.type == "cuda"
    torch.manual_seed(args.seed)
    if name == "hoisted_shared8":
        model = HoistedShared8(256, args.context).to(device)
    else:
        model = build_model(name, 256, args.context).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, betas=(0.9, 0.95),
                                  weight_decay=0.1, fused=use_cuda)

    def measure(count):
        if use_cuda:
            torch.cuda.synchronize()
        started = time.perf_counter()
        for _ in range(count):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_cuda):
                logits = model(inputs)
                loss = F.cross_entropy(logits.flatten(0, 1), labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        if use_cuda:
            torch.cuda.synchronize()
        return time.perf_counter() - started, loss.item()

    warmup_seconds, _ = measure(args.warmup)
    if use_cuda:
        torch.cuda.reset_peak_memory_stats()
    seconds, loss = measure(args.steps)
    return dict(variant=name, steps=args.steps, warmup_steps=args.warmup,
                warmup_seconds=warmup_seconds, seconds=seconds,
                bytes_per_second=inputs.numel() * args.steps / seconds,
                parameters=sum(p.numel() for p in model.parameters()), final_nats=loss,
                peak_allocated_bytes=torch.cuda.max_memory_allocated() if use_cuda else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--context", type=int, default=256)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.warmup, args.steps, args.rounds, args.batch, args.context) < 1:
        parser.error("batch, context, warmup, steps and rounds must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable")
    rng = torch.Generator().manual_seed(args.seed)
    stream = torch.randint(256, (args.batch, args.context + 1), generator=rng).to(args.device)
    inputs, labels = stream[:, :-1], stream[:, 1:].reshape(-1)
    variants = ("dense", "motif_small", "hoisted_shared8")
    prototype = Path(__file__).resolve().with_name("hoisted_shared8.py")
    sources = (Path(__file__), prototype, prototype.parent.parent / "lm_models.py")
    source_hashes = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in sources}
    print(json.dumps(dict(parameters=vars(args), torch=torch.__version__, cuda=torch.version.cuda,
                          device=torch.cuda.get_device_name() if stream.is_cuda else "CPU",
                          precision="BF16 autocast" if stream.is_cuda else "FP32",
                          sources=source_hashes)), flush=True)
    for round_index in range(args.rounds):
        offset = round_index % len(variants)
        for variant in variants[offset:] + variants[:offset]:
            result = timed_run(variant, args, inputs, labels)
            print(json.dumps(dict(round=round_index + 1, **result)), flush=True)


if __name__ == "__main__":
    main()

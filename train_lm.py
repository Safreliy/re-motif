"""Matched byte LM experiment on CUDA (BF16) or CPU (FP32)."""
import argparse
import hashlib
import json
import math
import platform
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from lm_models import build_model


def digest(data):
    return hashlib.sha256(data).hexdigest()


def load_data(root, device):
    metadata = json.loads((root / "metadata.json").read_bytes())
    streams = {}
    for split in ("train", "val", "test"):
        data = bytearray((root / f"{split}.bin").read_bytes())
        info = metadata["splits"][split]
        if digest(data) != info["sha256"] or len(data) != info["tokens"]:
            raise ValueError(f"corrupt {split}")
        streams[split] = torch.frombuffer(data, dtype=torch.uint8).to(device)
    return streams, metadata


def order_for(size, cfg):
    count = (size - 1) // cfg["context"]
    batch = cfg["batch"]
    length = count // batch * batch
    if not length:
        raise ValueError("training split smaller than a batch")
    rng = torch.Generator().manual_seed(cfg["seed"])
    return torch.cat([torch.randperm(count, generator=rng)[:length]
                      for _ in range(cfg["epochs"])]).view(-1, batch)


def loss(model, x, y, reduction="mean"):
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
        logits = model(x)
        return F.cross_entropy(logits.flatten(0, 1), y.reshape(-1), reduction=reduction)


@torch.no_grad()
def evaluate(model, stream, cfg):
    model.eval()
    t = cfg["context"]
    stride = cfg["batch"] * t
    total = torch.zeros((), device=stream.device, dtype=torch.float64)
    # Pad only the last input. Causality keeps earlier predictions unchanged.
    for start in range(0, len(stream) - 1, stride):
        data = stream[start:start + stride + 1].long()
        pad = (1 - data.numel()) % t
        x = F.pad(data[:-1], (0, pad)).view(-1, t)
        y = F.pad(data[1:], (0, pad), value=-100)
        total += loss(model, x, y, "sum")
    model.train()
    n = len(stream) - 1
    ce = total.item() / n
    return dict(tokens=n, nats=ce, bpb=ce / math.log(2), perplexity=math.exp(ce))


def train(variant, cfg, streams, order, output):
    device = order.device
    cuda = order.is_cuda
    torch.manual_seed(cfg["seed"])
    t = cfg["context"]
    model = build_model(variant, 256, t).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), betas=tuple(cfg["betas"]),
                                  weight_decay=cfg["weight_decay"], fused=cuda)
    offsets = torch.arange(t + 1, device=device)
    steps = len(order)
    stats = model.stats()
    print(variant, stats["parameters"], steps, flush=True)
    elapsed = 0
    if cuda:
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    start = time.perf_counter()
    accum = torch.zeros((), device=device)
    previous = 0
    for step, ids in enumerate(order, 1):
        warm = min(cfg["warmup"], steps)
        ratio = (step - warm) / max(1, steps - warm)
        lr = cfg["peak_lr"] * (step / warm if step <= warm else
                               0.55 + 0.45 * math.cos(math.pi * ratio))
        optimizer.param_groups[0]["lr"] = lr
        batch = streams["train"][ids[:, None] * t + offsets].long()
        optimizer.zero_grad(set_to_none=True)
        ce = loss(model, batch[:, :-1], batch[:, 1:])
        ce.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip"])
        optimizer.step()
        accum += ce.detach()
        if step % 100 == 0 or step in (20, steps):
            avg = accum.item() / (step - previous)
            if not math.isfinite(avg):
                raise FloatingPointError(variant)
            if cuda:
                torch.cuda.synchronize()
            elapsed += time.perf_counter() - start
            tokens = step * cfg["batch"] * t
            row = dict(step=step, tokens=tokens, lr=lr, train_nats=avg,
                       seconds=elapsed, tokens_per_second=tokens / elapsed)
            if step == steps or step % 500 == 0:
                row["val"] = evaluate(model, streams["val"], cfg)
            print(variant, row, flush=True)
            with (output / f"{variant}.jsonl").open("a") as log:
                print(json.dumps(row), file=log)
            previous = step
            accum.zero_()
            start = time.perf_counter()
    result = dict(model=stats, final=row, test=evaluate(model, streams["test"], cfg),
                  peak_allocated_bytes=torch.cuda.max_memory_allocated() if cuda else None)
    if model.basis is not None:
        result["basis_weight_norms"] = model.basis.weight.detach().flatten(1).norm(dim=1).tolist()
    print(variant, "test", result["test"], flush=True)
    (output / f"{variant}.json").write_text(json.dumps(result, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/lm.json"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_bytes())
    cuda = torch.cuda.is_available()
    device = "cuda" if cuda else "cpu"
    streams, metadata = load_data(args.data, device)
    order = order_for(len(streams["train"]), cfg)
    manifest = dict(config=cfg, corpus=metadata, torch=torch.__version__,
                    python=platform.python_version(), cuda=torch.version.cuda,
                    device=torch.cuda.get_device_name() if cuda else "cpu",
                    precision="bf16 autocast" if cuda else "fp32",
                    order_sha256=digest(order.numpy().tobytes()),
                    sources={name: digest(Path(__file__).with_name(name).read_bytes())
                             for name in ("train_lm.py", "lm_models.py")})
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    order = order.to(device)
    for variant in cfg["variants"]:
        train(variant, cfg, streams, order, args.out)


if __name__ == "__main__":
    main()

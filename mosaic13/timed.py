"""Mosaic13 #3651. One fresh process per fixed-time dev experiment."""
import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from data import sha
from model import Config, Model
from train import batch_at, evaluate, loss, read

ORDER = {
    17: ("shared", "tied", "dense", "narrow"),
    29: ("narrow", "dense", "tied", "shared"),
    43: ("dense", "shared", "narrow", "tied"),
}
JOBS = {f"{k}_{s}": (k, s) for s, kinds in ORDER.items() for k in kinds}
BUDGET = 48.0
BATCH = 32


def lr_at(elapsed):
    fraction = elapsed / BUDGET
    if fraction <= .05:
        return .003 * fraction / .05
    return .003 * (.55 + .45 * math.cos(math.pi * (fraction-.05)/.95))


def fit(model, opt, stream, b, t, cuda, clock=time.perf_counter):
    sync = torch.cuda.synchronize if cuda else lambda: None
    trace = []
    elapsed = 0.
    sync()
    start_epoch = time.time()
    start = clock()
    while elapsed < BUDGET:
        lr = lr_at(elapsed)
        for group in opt.param_groups:
            group["lr"] = lr
        opt.zero_grad(set_to_none=True)
        x, y = batch_at(stream, len(trace)+1, b, t)
        value = loss(model, x, y, cuda)
        value.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        sync()
        before = elapsed
        elapsed = clock() - start
        trace.append((elapsed, lr))
    return dict(start_epoch=start_epoch, utc_epoch=time.time(), trace=trace,
                step=len(trace), train_s=elapsed, before_last_s=before, lr=lr,
                overshoot_s=elapsed-BUDGET, tokens=len(trace)*b*t,
                tokens_s=len(trace)*b*t/elapsed)


def run(job, data, out, device="cuda"):
    kind, seed = JOBS[job]
    cuda = device == "cuda"
    path = out / (job + ".jsonl")
    if path.exists():
        raise FileExistsError(path)
    out.mkdir(exist_ok=True, parents=True)
    meta = read(data/"data.json")
    digest = sha(data/"data.json")
    for name in ("train.bin", "dev.bin", "dev.idx"):
        if sha(data/name) != meta["files"][name]:
            raise ValueError(f"changed data: {name}")
    torch.manual_seed(seed)
    cfg = Config(kind="dense" if kind == "narrow" else kind, seed=seed,
                 hidden=256 if kind == "narrow" else 768, blocks=8)
    if cfg.vocab != meta["vocab"]:
        raise ValueError("vocab mismatch")
    model = Model(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=.003, betas=(.9,.95),
                            weight_decay=.1, fused=cuda)
    stream = torch.as_tensor(np.fromfile(data/"train.bin", dtype="<u2").astype(np.int64),
                             device=device)
    if len(stream) <= BATCH*cfg.seq:
        raise ValueError("train stream too short")
    train = fit(model, opt, stream, BATCH, cfg.seq, cuda)
    dev = evaluate(model, data, "dev", BATCH, cfg.seq, device, cuda)
    result = dict(event="dev", job=job, order=list(JOBS).index(job), kind=kind,
                  seed=seed, config=asdict(cfg), device=device, bf16=cuda,
                  params=sum(p.numel() for p in model.parameters()),
                  data_sha256=digest, batch=BATCH, budget_s=BUDGET,
                  evaluation_end_epoch=time.time(), **train, **dev)
    line = json.dumps(result, allow_nan=False)
    with path.open("x", encoding="utf8") as f:
        print(line, file=f)
    print({k:v for k,v in result.items() if k not in ("trace","docs")})
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("timed"))
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--list", action="store_true")
    mode.add_argument("--job", choices=JOBS)
    args = p.parse_args()
    if args.list:
        print(*JOBS, sep="\n")
    else:
        run(args.job, args.data, args.out)

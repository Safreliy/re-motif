"""Sequential CUDA byte-LM calibration, training, and held-out evaluation."""
import argparse
import hashlib
import json
import math
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

from lm_models import build_model
from train_lm import evaluate, loss, order_for

MODELS = ("dense", "motif_small", "motif_untied")
CONTEXT = 256
BATCH = 32
TARGETS_PER_STEP = CONTEXT * BATCH
FULL_STEPS = 12288
STARTUP_STEPS = 120
CALIBRATION_STEPS = 200
CALIBRATION_BLOCKS = 3
DATA = {
    "train": (100663297, "15d17cf86059f28c31d6fcd044a68450be642a24c0d82f2839c3ede93e8c2e45"),
    "val": (1144248, "8ef749789ca0693435d20b3f81d5638c19edcebc5a68586dcf09bdf47ef9542f"),
    "test": (1287656, "bbf94c53a05abe9ee670d3b6343608095822c85e26de37c70b24fc571964574a"),
}
CFG = dict(context=CONTEXT, batch=BATCH, epochs=1)


def utc():
    return datetime.now(timezone.utc).isoformat()


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def emit(log, event, flags, **fields):
    row = dict(event=event, utc=utc(), run_id=log.name.removesuffix(".jsonl"),
               model=flags.model, seed=flags.seed, regime=flags.regime, **fields)
    line = json.dumps(row, allow_nan=False, sort_keys=True)
    with log.open("a", encoding="utf-8") as output:
        print(line, file=output)
    print(line, flush=True)


def load(root, split):
    stream = bytearray((root / f"{split}.bin").read_bytes())
    if (len(stream), sha256(stream)) != DATA[split]:
        raise ValueError(f"WikiText-103 clean {split} hash or length mismatch")
    return torch.frombuffer(stream, dtype=torch.uint8).to("cuda")


def synchronized_eval(model, stream):
    torch.cuda.synchronize()
    start = time.perf_counter()
    result = evaluate(model, stream, CFG)
    torch.cuda.synchronize()
    return result, time.perf_counter() - start


def learning_rate(step, steps, warm):
    if step == steps:
        return 0.0001
    if step <= warm:
        return 0.001 * step / warm
    fraction = (step - warm) / (steps - warm)
    return 0.001 * (0.55 + 0.45 * math.cos(math.pi * fraction))


def new_model(flags):
    torch.manual_seed(flags.seed)
    return build_model(flags.model, 256, CONTEXT).to("cuda")


def run(flags, log):
    train = load(flags.data, "train")
    val = None if flags.regime == "calibration" else load(flags.data, "val")
    order = order_for(train.numel(), dict(CFG, seed=flags.seed))
    order_hash = sha256(order.numpy().tobytes())
    order = order.to("cuda")
    offsets = torch.arange(CONTEXT + 1, device="cuda")
    steps = (CALIBRATION_STEPS * CALIBRATION_BLOCKS if flags.regime == "calibration"
             else flags.steps)
    warm = round(steps * 0.075)
    model = new_model(flags)
    stats = model.stats()
    source_dir = Path(__file__).resolve().parent
    corpus = {split: dict(bytes=DATA[split][0], sha256=DATA[split][1])
              for split in ("train", "val") if split != "val" or val is not None}
    emit(log, "config", flags, steps_planned=steps, warmup_steps=warm,
         budget_seconds=flags.budget_seconds,
         tolerance_seconds=flags.tolerance_seconds,
         budget_targets=steps * TARGETS_PER_STEP, targets_per_step=TARGETS_PER_STEP,
         context=CONTEXT, batch=BATCH, parameters=stats["parameters"], architecture=stats,
         corpus=corpus, order_sha256=order_hash, optimizer="fused AdamW",
         betas=[0.9, 0.95], weight_decay=0.1, grad_clip=1.0,
         peak_lr=0.001, terminal_lr=0.0001, precision="bf16 autocast",
         framework="eager", torch=torch.__version__, python=platform.python_version(),
         cuda=torch.version.cuda, device=torch.cuda.get_device_name(),
         sources={name: sha256((source_dir / name).read_bytes())
                  for name in (Path(__file__).name, "lm_models.py", "train_lm.py")})

    parameters = tuple(model.parameters())
    optimizer = torch.optim.AdamW(parameters, betas=(0.9, 0.95),
                                  weight_decay=0.1, fused=True)
    # Exercise the same kernels and allocate AdamW state without changing the
    # initial parameters or carrying warm-up gradients/moments into training.
    torch.cuda.synchronize()
    start = time.perf_counter()
    for ids in order[:STARTUP_STEPS]:
        optimizer.param_groups[0]["lr"] = 0.001
        batch = train[ids[:, None] * CONTEXT + offsets].long()
        optimizer.zero_grad(set_to_none=True)
        ce = loss(model, batch[:, :-1], batch[:, 1:])
        ce.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1.0)
        optimizer.step()
    torch.cuda.synchronize()
    warmup_seconds = time.perf_counter() - start
    emit(log, "startup", flags, compile_seconds=0.0,
         warmup_seconds=warmup_seconds, warmup_steps=STARTUP_STEPS)
    del optimizer, parameters, model, ce, batch
    model = new_model(flags)
    parameters = tuple(model.parameters())
    optimizer = torch.optim.AdamW(parameters, betas=(0.9, 0.95),
                                  weight_decay=0.1, fused=True)

    elapsed = 0.0
    eval_seconds = 0.0
    previous = 0
    val_bpb = None
    calibration = flags.regime == "calibration"
    period = CALIBRATION_STEPS if calibration else 100
    accum = torch.zeros((), device="cuda")
    train_peak = torch.cuda.memory_allocated()
    train_reserved_peak = torch.cuda.memory_reserved()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for step, ids in enumerate(order[:steps], 1):
        lr = learning_rate(step, steps, warm)
        optimizer.param_groups[0]["lr"] = lr
        batch = train[ids[:, None] * CONTEXT + offsets].long()
        optimizer.zero_grad(set_to_none=True)
        ce = loss(model, batch[:, :-1], batch[:, 1:])
        ce.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1.0)
        optimizer.step()
        accum += ce.detach()
        if step % period != 0 and step != steps:
            continue
        torch.cuda.synchronize()
        block = time.perf_counter() - start
        elapsed += block
        train_peak = max(train_peak, torch.cuda.max_memory_allocated())
        train_reserved_peak = max(train_reserved_peak, torch.cuda.max_memory_reserved())
        nats = accum.item() / (step - previous)
        if not math.isfinite(nats):
            raise FloatingPointError(f"nonfinite train loss at step {step}")
        targets = step * TARGETS_PER_STEP
        emit(log, "train", flags, step=step, targets=targets, train_seconds=elapsed,
             block_seconds=block, block_steps=step - previous, lr=lr,
             train_nats=nats, bpb=nats / math.log(2), bytes_per_second=targets / elapsed)
        if not calibration and (step % 500 == 0 or step == steps):
            result, seconds = synchronized_eval(model, val)
            eval_seconds += seconds
            val_bpb = result["bpb"]
            emit(log, "val", flags, step=step, targets=targets, train_seconds=elapsed,
                 lr=lr, nats=result["nats"], bpb=val_bpb,
                 val_targets=result["tokens"], eval_seconds=seconds)
        previous = step
        accum.zero_()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        start = time.perf_counter()
    if not calibration:
        torch.save(dict(state=model.state_dict(), model=flags.model,
                        seed=flags.seed, step=steps, lr=lr), log.with_suffix(".pt"))
    emit(log, "final", flags, step=steps, targets=steps * TARGETS_PER_STEP,
         train_seconds=elapsed, lr=lr, warmup_steps=warm, val_bpb=val_bpb,
         bytes_per_second=steps * TARGETS_PER_STEP / elapsed,
         peak_vram_bytes=train_peak, peak_reserved_bytes=train_reserved_peak,
         parameters=stats["parameters"], compile_seconds=0.0,
         warmup_seconds=warmup_seconds, eval_seconds=eval_seconds,
         schedule_complete=lr == 0.0001)


def test(flags, log):
    rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    config, final = rows[0], rows[-1]
    if (config["event"] != "config" or final["event"] != "final"
            or not final["schedule_complete"]
            or (config["model"], config["seed"], config["regime"])
            != (flags.model, flags.seed, flags.regime)):
        raise ValueError(f"missing matching final training result for {log.name}")
    checkpoint = torch.load(log.with_suffix(".pt"), map_location="cpu", weights_only=True)
    if (checkpoint["model"], checkpoint["seed"], checkpoint["step"], checkpoint["lr"]) != (
            flags.model, flags.seed, final["step"], final["lr"]):
        raise ValueError("checkpoint does not match training endpoint")
    model = new_model(flags)
    model.load_state_dict(checkpoint["state"])
    result, seconds = synchronized_eval(model, load(flags.data, "test"))
    emit(log, "test", flags, step=final["step"], train_seconds=final["train_seconds"],
         targets=final["targets"], test_targets=result["tokens"], test_nats=result["nats"],
         test_bpb=result["bpb"], eval_seconds=seconds,
         verified_test_sha256=DATA["test"][1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("run", "test"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--regime", choices=("calibration", "time", "bytes"), required=True)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--budget-seconds", type=float)
    parser.add_argument("--tolerance-seconds", type=float)
    flags = parser.parse_args()
    if flags.mode == "test" and flags.regime == "calibration":
        parser.error("calibration has no test")
    if flags.mode == "run" and flags.regime != "calibration":
        if flags.steps is None or not 2 <= flags.steps <= FULL_STEPS:
            parser.error(f"--steps must be between 2 and {FULL_STEPS}")
        if flags.regime == "bytes" and flags.steps != FULL_STEPS:
            parser.error(f"equal-byte runs require {FULL_STEPS} steps")
        if flags.regime == "time" and (
                not flags.budget_seconds or not flags.tolerance_seconds):
            parser.error("time runs require budget and tolerance")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("This experiment requires CUDA with BF16")
    if "RTX 5070 Ti" not in torch.cuda.get_device_name():
        raise RuntimeError("Expected NVIDIA RTX 5070 Ti")
    if flags.mode == "test":
        test(flags, flags.log)
    else:
        flags.log.parent.mkdir(parents=True, exist_ok=True)
        flags.log.touch(exist_ok=False)
        run(flags, flags.log)


if __name__ == "__main__":
    main()

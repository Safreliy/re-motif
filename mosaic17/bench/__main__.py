import argparse
import gc
import json
import time
from pathlib import Path

import torch
from train import build_model

from .metrics import check, summarize
from .runner import Runner

SEED = 170704
PAIRS = [
    ("stock+graph", "views+graph"),
    ("stock", "views+graph"),
    ("views", "views+graph"),
    ("views", "pack"),
    ("pack", "fusion"),
]


def clean():
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()


def run_case(args, batch, mode, emit):
    clean()
    model = build_model("bank:matrix_gate", SEED)
    weights = [p.detach().cuda() for p in model.parameters()]
    tokens = torch.randint(4096, (batch, 513), generator=torch.Generator().manual_seed(SEED))
    data = tuple(t.contiguous().cuda() for t in (tokens[:, :-1], tokens[:, 1:]))
    paths = list(dict.fromkeys(p for pair in args.pairs for p in pair))
    accepted = dict.fromkeys(paths, True)

    def create(path, precision):
        from copy import deepcopy
        return Runner(deepcopy(model).cuda(), data, path, mode, precision, args.warm)

    for precision in ("fp32", "bf16"):
        ref = create("stock", precision).snapshot(weights)
        for path in paths:
            clean()
            test = create(path, precision).snapshot(weights)
            result = check(ref, test, precision)
            emit("check", batch=batch, mode=mode, precision=precision, path=path, **result)
            accepted[path] &= result["passed"]
            del test
        del ref

    for a, b in args.pairs:
        for precision in args.precisions:
            if time.monotonic() > args.deadline:
                return
            key = dict(batch=batch, mode=mode, precision=precision, A_path=a, B_path=b)
            if not accepted[a] or not accepted[b]:
                emit("excluded", **key)
                continue
            measure_pair(create, weights, args, emit, key)


def measure_pair(create, weights, args, emit, key):
    runners = {}
    for side in "AB":
        clean()
        torch.cuda.reset_peak_memory_stats()
        start = torch.cuda.memory_allocated()
        t = time.perf_counter()
        runner = create(key[side+"_path"], key["precision"])
        runners[side] = runner
        runner.reset(weights)
        runner.run()
        torch.cuda.synchronize()
        emit("setup", **key, side=side, seconds=time.perf_counter()-t,
             peak_allocated_bytes=torch.cuda.max_memory_allocated()-start,
             process_peak_reserved_bytes=torch.cuda.max_memory_reserved())
    n = args.iters or {"train": 6, "prefill": 12, "decode": 64}[key["mode"]]
    rows = []
    for block in range(args.blocks):
        if time.monotonic() > args.deadline:
            break
        samples = []
        for side in "ABBA":
            runner = runners[side]
            runner.reset(weights)
            runner.run()
            samples.append(dict(side=side, **runner.measure(n)))
        emit("abba", **key, block=block, samples=samples)
        rows.append(samples)
    if rows:
        emit("summary", **key, complete=len(rows)==args.blocks, **summarize(rows))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seconds", type=int, default=1800)
    parser.add_argument("--warm", type=int, default=4)
    parser.add_argument("--blocks", type=int, default=7)
    parser.add_argument("--iters", type=int)
    parser.add_argument("--pairs", type=int, nargs="+", default=list(range(len(PAIRS))))
    parser.add_argument("--batches", type=int, nargs="+", default=[16, 1])
    parser.add_argument("--modes", nargs="+", default=["train", "prefill", "decode"])
    parser.add_argument("--precisions", nargs="+", default=["bf16", "fp32"],
                        choices=["fp32", "bf16"])
    args = parser.parse_args()
    args.pairs = [PAIRS[i] for i in args.pairs]
    args.deadline = time.monotonic()+args.seconds
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("x", encoding="utf-8") as f:
        def emit(kind, **fields):
            row = json.dumps(dict(kind=kind, utc=time.time(), **fields), default=str)
            print(row, file=f, flush=True)
            if kind != "abba":
                print(row, flush=True)
        emit("config", args=vars(args), torch=torch.__version__, cuda=torch.version.cuda,
             gpu=torch.cuda.get_device_name(), seed=SEED,
             flash=torch.backends.cuda.flash_sdp_enabled(),
             efficient=torch.backends.cuda.mem_efficient_sdp_enabled())
        with torch.cuda.stream(torch.cuda.Stream()):
            for batch in args.batches:
                for mode in args.modes:
                    if time.monotonic() > args.deadline:
                        emit("time_limit")
                        return
                    run_case(args, batch, mode, emit)
        emit("end")


if __name__ == "__main__":
    main()

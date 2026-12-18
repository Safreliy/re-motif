"""python -m mosaic18.bench18 --variant narrow [--weights ...]"""
import argparse
import gc
import json
import statistics as stats
import time
from pathlib import Path

import numpy as np
import torch
from .accelerate18 import TrainGraph, backward
from .check_graph18 import validate, relative
from .train import build_model, batch_at, sha


def emit(**values):
    print(json.dumps(values, allow_nan=False), flush=True)


def optimizer(m):
    return torch.optim.AdamW(m.parameters(), lr=.0005, betas=(.9, .95),
                             weight_decay=.1, fused=True)


def clean():
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def measure(call, tokens, loops, steps=9):
    sync = torch.cuda.synchronize
    for _ in range(4):
        call()
    sync()
    samples = []
    for _ in range(steps):
        start = time.perf_counter()
        for _ in range(loops):
            call()
            sync()
        samples.append((time.perf_counter()-start)*1e3/loops)
    peak = torch.cuda.max_memory_allocated()
    med = stats.median(samples)
    return dict(ms=samples, median_ms=med, tok_s=tokens*1e3/med, loops=loops,
                mad_ms=stats.median(abs(x-med) for x in samples), peak_bytes=peak,
                reserved_bytes=torch.cuda.max_memory_reserved())


def training(model, batches, replay, optimizer_factory=optimizer):
    opt = optimizer_factory(model)
    graph = TrainGraph(model, *batches[0]) if replay else None
    pos = 0

    def call():
        nonlocal pos
        x, y = batches[pos % len(batches)]
        pos += 1
        loss = graph(x, y) if graph else backward(model, x, y, True)[0]
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        return loss

    result = measure(call, batches[0][0].numel(), 1, 16)
    result.update(prepare_s=graph.prepare_s if graph else 0., end_loss=call().item())
    return result


@torch.no_grad()
def inference(model, ids, replay, decode):
    model.eval().bfloat16()
    sync = torch.cuda.synchronize
    sync()
    start = time.perf_counter()
    past = model(ids[:, :-1], use_cache=True)[1] if decode else None
    sync()
    kv_s = time.perf_counter() - start
    x = ids[:, -1:] if decode else ids

    def run():
        return model(x, use_cache=True, past=past)[0]

    expected = run()
    err = prepare = 0.
    call = run
    if replay:
        sync()
        start = time.perf_counter()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                run()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            output = run()
        graph.replay()
        sync()
        prepare = time.perf_counter()-start
        err = relative([expected], [output])
        if not err <= .001:
            raise ValueError(f"inference graph relative error {err}")
        call = graph.replay
    del expected
    sync()
    torch.cuda.reset_peak_memory_stats()
    result = measure(call, x.numel(), 16 if decode else 3)
    result.update(prepare_s=prepare, kv_s=kv_s, replay_error=err)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--variant', required=True)
    p.add_argument('--weights', type=Path)
    p.add_argument('--data', type=Path, default=Path(r'D:\MosaicXV\extended'))
    p.add_argument('--views', action='store_true', help='compare graph pack vs graph views')
    p.add_argument('--train-only', action='store_true')
    p.add_argument('--check-only', action='store_true')
    args = p.parse_args()
    state = torch.load(args.weights, map_location='cpu', weights_only=True) if args.weights else None
    emit(variant=args.variant, sha256=sha(args.weights) if state else None,
         torch=torch.__version__, gpu=torch.cuda.get_device_name(), views=args.views)

    def factory():
        m = build_model(args.variant, 180701)
        if state is not None:
            m.load_state_dict(state)
        return m.cuda()

    train = torch.tensor(np.fromfile(args.data/'train.bin', '<u2', count=8192*16+1)
                         .astype('int32'), device='cuda')
    batches = [batch_at(train, i+1, 16, 512) for i in range(16)]
    passed = True
    for amp in (False, True):
        clean()
        check = batches if amp else [(x[:2], y[:2]) for x,y in batches[:4]]
        result = validate(factory, check, amp, optimizer, views=args.views)
        emit(check='bf16' if amp else 'fp32', **result)
        passed &= result['passed']
    if not passed:
        raise RuntimeError('equivalence failure')
    if args.check_only:
        return
    tasks = [('train',16)]
    if not args.train_only:
        tasks.extend((mode,b) for mode in ('prefill','decode') for b in (1,16))
    for mode,b in tasks:
        for i,alt in enumerate((False,True,True,False)):
            clean()
            model = factory()
            model.ffn.use_views = args.views and alt
            replay = args.views or alt
            if mode == 'train':
                result = training(model, batches, replay)
            else:
                result = inference(model, batches[0][0][:b], replay, mode=='decode')
            emit(mode=mode, batch=b, block=i, graph=replay, views=model.ffn.use_views, **result)
            del model


if __name__ == '__main__':
    main()

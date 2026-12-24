"""Time eager and captured prefill, KV decode, and selected FFN nodes."""

import argparse
from contextlib import nullcontext
import gc
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import time
from unittest.mock import patch

import torch
import torch.nn.functional as F

from mosaic26.e.parity import load_model, set_reuse
from mosaic26.e.moe import SparseExperts
from mosaic26.e.probe_after_train import producer_checkpoint_sha


class CachedLM:
    """Preallocated KV storage. Each timed decode overwrites its output slot."""

    def __init__(self, model, batch, device, dtype, sparse=False):
        self.model = model
        width = model.emb.embedding_dim
        shape = (batch, width // 64, model.pos.shape[0], 64)
        self.cache = [
            (torch.empty(shape, device=device, dtype=dtype),
             torch.empty(shape, device=device, dtype=dtype))
            for _ in model.blocks
        ]
        self.experts = [SparseExperts(block.ff, dtype) for block in model.blocks] if sparse else None

    def __call__(self, tokens, start):
        stop = start + tokens.shape[1]
        if start and tokens.shape[1] != 1:
            raise ValueError("Incremental decode takes one token")
        model = self.model
        x = model.emb(tokens) + model.pos[start:stop]
        for layer, (block, (keys, values)) in enumerate(zip(model.blocks, self.cache)):
            q, k, v = [
                tensor.unflatten(-1, (-1, 64)).transpose(1, 2)
                for tensor in block.qkv(block.ln(x)).chunk(3, -1)
            ]
            keys[:, :, start:stop].copy_(k)
            values[:, :, start:stop].copy_(v)
            y = F.scaled_dot_product_attention(
                q, keys[:, :, :stop], values[:, :, :stop], is_causal=(start == 0),
            )
            x = x + block.out(y.transpose(1, 2).flatten(2))
            ff_input = block.pre(x)
            if self.experts is None:
                y, _ = block.ff(ff_input)
            else:
                y = self.experts[layer](ff_input, grouped=start == 0)
            x = x + y
        return F.linear(model.norm(x), model.emb.weight)


def measure(forward, tokens, repeats):
    for _ in range(4):
        forward()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    durations = []
    for _ in range(repeats):
        begin = time.perf_counter()
        forward()
        torch.cuda.synchronize()
        durations.append((time.perf_counter() - begin) * 1000)
    sample = sorted(durations)
    return {
        "p50_ms": sample[math.ceil(0.50 * repeats) - 1],
        "p95_ms": sample[math.ceil(0.95 * repeats) - 1],
        "tokens_per_s": tokens * repeats * 1000 / sum(durations),
        "baseline_allocated_bytes": baseline,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        "latency_ms": durations,
    }


def capture(forward, stream=None):
    current = torch.cuda.current_stream()
    stream = stream or torch.cuda.Stream()
    if current != stream:
        stream.wait_stream(current)
    with torch.cuda.stream(stream):
        for _ in range(4):
            forward()
    if current != stream:
        current.wait_stream(stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        output = forward()
    graph.replay()
    torch.cuda.synchronize()
    return graph, output


def profile_call(emit, forward, tokens, repeats, meta, backend):
    if backend == "eager":
        emit(**meta, backend=backend, **measure(forward, tokens, repeats))
        return
    try:
        expected = forward().clone()
        start = time.perf_counter()
        graph, output = capture(forward)
        setup = time.perf_counter() - start
        torch.testing.assert_close(output, expected, rtol=2e-4, atol=3e-5)
        del expected
        emit(**meta, backend=backend, setup_seconds=setup, **measure(graph.replay, tokens, repeats))
    except (RuntimeError, AssertionError) as exc:
        emit(**meta, backend=backend, error=str(exc))


def compare_kv(model, cached, tokens):
    full = model(tokens)[0]
    prefix_len = tokens.shape[1] - 1
    prefill = cached(tokens[:, :-1], 0)
    decode = cached(tokens[:, -1:], prefix_len)
    delta = (full[:, -1:].float() - decode.float()).abs()
    reference = model(tokens[:, :-1])[0].float()
    targets = tokens[:, 1:].reshape(-1)
    prefix_nll = F.cross_entropy(prefill.float().flatten(0, 1), targets)
    reference_nll = F.cross_entropy(reference.flatten(0, 1), targets)
    return {
        "decode_max_abs": delta.max().item(),
        "decode_relative_l2": delta.norm().item() / max(full[:, -1:].float().norm().item(), 1e-8),
        "prefill_max_abs": (reference - prefill.float()).abs().max().item(),
        "prefill_nll_delta": (prefix_nll - reference_nll).item(),
    }


def cal_prefixes(args, device):
    if args.cal is None:
        return None
    data = args.cal.read_bytes()
    if hashlib.sha256(data).hexdigest() != args.cal_sha256:
        raise ValueError("cal SHA does not match the fixed input")
    docs = torch.frombuffer(bytearray(data), dtype=torch.uint8).reshape(-1, 4097)
    if docs.shape[0] < 8 or args.context > docs.shape[1]:
        raise ValueError("Insufficient cal prefixes for B1 and B8")
    return docs[:8, :args.context].long().to(device)


@torch.inference_mode()
def benchmark(args, emit):
    device = torch.device("cuda")
    prefixes = cal_prefixes(args, device)
    manifests = getattr(args, "train_manifest", {})
    for name, path in args.model:
        path = Path(path)
        manifest = manifests.get(name)
        expected = producer_checkpoint_sha(path, manifest) if manifest is not None else None
        model, digest = load_model(path, device, expected)
        routed = hasattr(model.blocks[0].ff, "recipe")
        precisions = ["bf16", "fp32"] if args.dtype == "both" else [args.dtype]
        for precision in precisions:
            bf16 = precision == "bf16"
            dtype = torch.bfloat16 if bf16 else torch.float32
            same_order_reference = {}
            for reuse in ([True, False] if routed else [True]):
                set_reuse(model, reuse)
                kind = model.blocks[0].ff.kind
                sparse_options = (False, True) if kind in ("moe", "wide") else (False,)
                for batch, sparse in ((b, s) for b in (1, 8) for s in sparse_options):
                    if prefixes is None:
                        rng = torch.Generator(device=device).manual_seed(2605 + batch)
                        tokens = torch.randint(256, (batch, args.context), generator=rng, device=device)
                    else:
                        tokens = prefixes[:batch]
                    cached = CachedLM(model, batch, device, dtype, sparse=sparse)
                    meta = dict(model=name, sha256=digest, dtype=precision, batch=batch,
                                reuse=reuse if routed else None,
                                expert_path="sparse" if sparse else "model",
                                sample="synthetic" if prefixes is None else "cal_prefix")

                    def prefill():
                        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
                            return cached(tokens[:, :-1], 0)

                    def decode():
                        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
                            return cached(tokens[:, -1:], args.context - 1)

                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
                        kv = compare_kv(model, cached, tokens)
                    emit(**meta, scope="kv_parity", **kv)
                    if args.same_order and routed:
                        prefix = prefill().float().cpu()
                        token = decode().float().cpu()
                        if reuse:
                            same_order_reference[batch] = (prefix, token)
                        else:
                            previous_prefix, previous_token = same_order_reference.pop(batch)
                            emit(**meta, scope="same_order_parity",
                                 prefill_max_abs=(prefix - previous_prefix).abs().max().item(),
                                 decode_max_abs=(token - previous_token).abs().max().item())
                    for backend in args.backend:
                        if backend == "eager" or not sparse:
                            profile_call(emit, prefill, batch * (args.context - 1), args.repeats,
                                         dict(**meta, scope="prefill", context=args.context - 1), backend)
                        prefill()
                        profile_call(emit, decode, batch, args.repeats,
                                     dict(**meta, scope="decode_kv", context=args.context), backend)
                    del cached
                    if routed:
                        block = model.blocks[len(model.blocks) // 2]
                        x = torch.randn(batch, args.context - 1, model.emb.embedding_dim,
                                        device=device)
                        projected = torch.randn(batch, args.context - 1, block.ff.shared,
                                                device=device, dtype=dtype)

                        def ff():
                            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
                                return block.ff(x)[0]

                        def bank():
                            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
                                return block.ff.bank(projected)

                        for label, fn in (("ffn", ff), ("bank_tree", bank)):
                            profile_call(emit, fn, x.shape[0] * x.shape[1], args.repeats,
                                         dict(**meta, scope=label, context=x.shape[1]), "eager")
        del model
        gc.collect()
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--model", nargs=2, action="append", required=True, metavar=("NAME", "PT"))
    parser.add_argument("--train-manifest", nargs=2, action="append", default=[], metavar=("NAME", "SHA256"))
    parser.add_argument("--dtype", choices=("bf16", "fp32", "both"), default="both")
    parser.add_argument("--backend", nargs="+", choices=("eager", "graph"), default=("eager", "graph"))
    parser.add_argument("--context", type=int, default=256)
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--same-order", action="store_true")
    parser.add_argument("--cal", type=Path)
    parser.add_argument("--cal-sha256")
    args = parser.parse_args()
    if args.context < 2 or args.repeats < 1:
        raise ValueError("context >= 2 and repeats >= 1 are required")
    if args.train_manifest:
        names = {name for name, _ in args.model}
        manifests = dict(args.train_manifest)
        if len(names) != len(args.model) or len(manifests) != len(args.train_manifest) or names != manifests.keys():
            raise ValueError("Supply one training manifest SHA for every model")
    args.train_manifest = dict(args.train_manifest)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(2605)
    mixing = nullcontext()
    if args.same_order:
        from mosaic26.e.route_parity import aligned_shared

        def weighted_terms(ff, x, projected, route_ids, mixture, recipe):
            projection = "reuse" if ff.reuse else "sliced"
            return aligned_shared(ff, x, projected, route_ids, mixture, recipe, projection)

        mixing = patch("mosaic26.e.reuse.routed_shared", weighted_terms)
    with args.out.open("x", encoding="utf-8") as output, mixing:
        def emit(**row):
            print(json.dumps({"same_order": args.same_order, **row}, allow_nan=False),
                  file=output, flush=True)

        emit(scope="environment", torch=torch.__version__, cuda=torch.version.cuda,
             triton_available=importlib.util.find_spec("triton") is not None, tf32=False,
             cal_sha256=args.cal_sha256)
        benchmark(args, emit)


if __name__ == "__main__":
    main()

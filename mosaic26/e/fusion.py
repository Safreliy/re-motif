"""Profile packed weights and folded FP32 alignment at fixed checkpoints."""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F

from mosaic26.e.bench import CachedLM, profile_call
from mosaic26.e.parity import load_model, set_reuse


class FusedProjection(nn.Module):
    def __init__(self, source):
        super().__init__()
        if not hasattr(source.U, "up") or not hasattr(source.V, "up"):
            raise ValueError("Both trained alignment maps are required for projection fusion")
        base = source.projection_weight().float()
        identity = torch.eye(base.shape[0], dtype=base.dtype, device=base.device)
        input_map = identity + source.U.up.weight @ source.U.down.weight
        output_map = identity + source.V.up.weight @ source.V.down.weight
        self.register_buffer("weight", output_map @ base @ input_map)

    def forward(self, x):
        return F.linear(x, self.weight)


class PackedProjection(nn.Module):
    """Keep the original alignment arithmetic and pack the shared weight once."""

    def __init__(self, source):
        super().__init__()
        self.U = source.U
        self.V = source.V
        self.register_buffer("weight", source.projection_weight().detach())

    def forward(self, x):
        return self.V(F.linear(self.U(x), self.weight))


@contextmanager
def fold_model(model, variant="fold"):
    original = [block.ff.node for block in model.blocks]
    projected = FusedProjection if variant == "fold" else PackedProjection
    fused = [projected(node) for node in original]
    try:
        for block, node in zip(model.blocks, fused):
            block.ff.node = node
        yield sum(node.weight.numel() * node.weight.element_size() for node in fused)
    finally:
        for block, node in zip(model.blocks, original):
            block.ff.node = node


@torch.inference_mode()
def benchmark(args, emit):
    device = torch.device("cuda")
    model, sha = load_model(args.checkpoint, device)
    if args.checkpoint_sha256 and sha != args.checkpoint_sha256:
        raise ValueError(f"Checkpoint SHA mismatch: {sha}")
    set_reuse(model, True)
    bf16 = args.dtype == "bf16"
    dtype = torch.bfloat16 if bf16 else torch.float32
    for batch in (1, 8):
        rng = torch.Generator(device=device).manual_seed(2605 + batch)
        tokens = torch.randint(256, (batch, 256), generator=rng, device=device)
        cached = CachedLM(model, batch, device, dtype)

        def prefill():
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
                return cached(tokens[:, :-1], 0)

        def decode():
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
                return cached(tokens[:, -1:], 255)

        def profile(optimized, added_bytes):
            for label, fn, count in (("prefill", prefill, batch * 255), ("decode_kv", decode, batch)):
                for backend in ("eager", "graph"):
                    profile_call(emit, fn, count, args.repeats, {
                        "scope": label, "batch": batch, "checkpoint_sha256": sha,
                        "dtype": args.dtype, "folded": optimized and args.variant == "fold",
                        "folded_weight_bytes": added_bytes if args.variant == "fold" else 0,
                        "materialized_weight_bytes": added_bytes,
                        "variant": args.variant if optimized else "original",
                    }, backend)

        prefix = prefill().clone()
        token = decode().clone()
        profile(False, 0)
        with fold_model(model, args.variant) as weight_bytes:
            fused_prefix = prefill()
            fused_token = decode()
            tolerances = dict(atol=0.0, rtol=0.0) if args.variant == "pack" else dict(atol=3e-5, rtol=2e-4)
            torch.testing.assert_close(fused_prefix, prefix, **tolerances)
            torch.testing.assert_close(fused_token, token, **tolerances)
            emit(scope=f"{args.variant}_parity", batch=batch, checkpoint_sha256=sha, dtype=args.dtype,
                 prefill_max_abs=(fused_prefix - prefix).abs().max().item(),
                 decode_max_abs=(fused_token - token).abs().max().item(),
                 folded_weight_bytes=weight_bytes if args.variant == "fold" else 0,
                 materialized_weight_bytes=weight_bytes)
            del prefix, token, fused_prefix, fused_token
            profile(True, weight_bytes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--checkpoint-sha256")
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--variant", choices=("fold", "pack"), default="fold")
    parser.add_argument("--dtype", choices=("fp32", "bf16"), default="fp32")
    args = parser.parse_args()
    if args.variant == "fold" and args.dtype == "bf16":
        parser.error("FP32 folding and BF16 packing have separate arithmetic contracts")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    with args.out.open("x", encoding="utf-8") as output:
        def emit(**row):
            print(json.dumps(row, allow_nan=False), file=output, flush=True)

        benchmark(args, emit)


if __name__ == "__main__":
    main()

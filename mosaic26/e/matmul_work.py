"""Count executed GEMMs in the actual reuse and repeat training graphs."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode

from mosaic26.e.parity import load_model, set_reuse


class MatmulTrace(TorchDispatchMode):
    """Count inspected GEMM shapes and record opaque attention separately."""

    def __init__(self):
        self.shapes = Counter()
        self.attention = Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        name = str(func)
        if func in (torch.ops.aten.mm.default, torch.ops.aten.bmm.default):
            left, right = args[:2]
        elif func == torch.ops.aten.addmm.default:
            left, right = args[1:3]
        else:
            left = right = None
            if "_scaled_dot_product" in name:
                self.attention[name] += 1
        if left is not None:
            shape = (name, tuple(left.shape), tuple(right.shape))
            self.shapes[shape] += 1
        return func(*args, **(kwargs or {}))

    def summary(self):
        matmuls = []
        for (op, left, right), calls in sorted(self.shapes.items()):
            flops = 2 * math.prod(left) * right[-1] * calls
            matmuls.append(
                dict(op=op, left=left, right=right, calls=calls, matmul_flops=flops)
            )
        return {
            "matmuls": matmuls,
            "matmul_calls": sum(row["calls"] for row in matmuls),
            "matmul_flops": sum(row["matmul_flops"] for row in matmuls),
            "opaque_attention_calls": dict(self.attention),
        }

    def projection_calls(self, tokens, width, outputs):
        return sum(
            calls
            for (_, left, right), calls in self.shapes.items()
            if math.prod(left[:-1]) == tokens and left[-1] == width
            and right[-2:] == (width, outputs)
        )


def measure(model, tokens, reuse, bf16):
    set_reuse(model, reuse)
    model.zero_grad(set_to_none=True)
    ffns = [block.ff for block in model.blocks]
    widths = {(ff.up.in_features, ff.up.out_features, ff.shared) for ff in ffns}
    if len(widths) != 1:
        raise ValueError("This audit expects a routed model with common FFN widths")
    width, full_channels, shared_channels = widths.pop()
    xy = tokens[:, :-1]
    positions = xy.numel()
    with MatmulTrace() as forward:
        with torch.autocast(xy.device.type, dtype=torch.bfloat16, enabled=bf16):
            logits, balance = model(xy)
            nll = F.cross_entropy(logits.flatten(0, 1).float(), tokens[:, 1:].reshape(-1))
            objective = nll + 0.01 * balance
    with MatmulTrace() as backward:
        objective.backward()
    projections = {
        "full_up": forward.projection_calls(positions, width, full_channels),
        "shared_rows_up": forward.projection_calls(positions, width, shared_channels),
    }
    if projections != {"full_up": len(ffns), "shared_rows_up": 0 if reuse else len(ffns)}:
        raise AssertionError(f"Unexpected executed input projections: {projections}")
    return {
        "dtype": "bf16" if bf16 else "fp32",
        "batch": xy.shape[0],
        "context": xy.shape[1],
        "reuse": reuse,
        "tokens": positions,
        "forward": forward.summary(),
        "backward": backward.summary(),
        "forward_input_projections": projections,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--checkpoint-sha256", required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(2605)
    device = torch.device(args.device)
    model, sha = load_model(args.checkpoint, device)
    if sha != args.checkpoint_sha256:
        raise ValueError("Checkpoint SHA mismatch")
    with args.out.open("x", encoding="utf-8") as output:
        for batch, length in ((1, 32), (8, 64)):
            tokens = torch.randint(256, (batch, length + 1), device=device)
            for bf16 in (False, True):
                for reuse in (True, False):
                    result = measure(model, tokens, reuse, bf16)
                    result["checkpoint_sha256"] = sha
                    print(json.dumps(result, allow_nan=False), file=output, flush=True)


if __name__ == "__main__":
    main()

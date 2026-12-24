"""Time the routed FFN operators and each Tree invocation separately."""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from mosaic26.e.bench import measure
from mosaic26.e.parity import load_model, set_reuse


@torch.inference_mode()
def benchmark(args, emit):
    device = torch.device("cuda")
    model, sha = load_model(args.checkpoint, device)
    if sha != args.checkpoint_sha256:
        raise ValueError("Checkpoint SHA mismatch")
    set_reuse(model, True)
    layers = sorted({0, len(model.blocks) // 2, len(model.blocks) - 1})
    for precision in ("bf16", "fp32"):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=precision == "bf16"):
            for batch, length in ((1, 1), (8, 1), (1, 255), (8, 255)):
                seed = 2605 + batch * 256 + length
                rng = torch.Generator(device=device).manual_seed(seed)
                x = torch.randn(batch, length, model.emb.embedding_dim, device=device, generator=rng)
                for layer in layers:
                    ff = model.blocks[layer].ff
                    node_inputs = []
                    hook = ff.node.register_forward_pre_hook(
                        lambda _module, args: node_inputs.append(args[0]),
                    )
                    try:
                        ff(x)
                    finally:
                        hook.remove()

                    top, ids = ff.router(x).float().topk(2)
                    mix = top.softmax(-1)
                    recipe = ff.spec(ff.recipe)

                    def coefficients():
                        return (recipe[ids].float() * mix.float().unsqueeze(-1)).sum(dim=-2)

                    operations = [
                        ("input_projection", lambda: F.silu(ff.up(x))),
                        ("router_top2", lambda: ff.router(x).float().topk(2)),
                        ("recipe_gather_sum", coefficients),
                        *[
                            (f"tree_depth_{depth + 1}", lambda value=value: F.silu(ff.node(value)))
                            for depth, value in enumerate(node_inputs)
                        ],
                    ]
                    for scope, forward in operations:
                        emit(scope=scope, layer=layer, layer_count=len(model.blocks),
                             batch=batch, context=length, dtype=precision, sha256=sha,
                             **measure(forward, batch * length, args.repeats))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--checkpoint-sha256", required=True)
    parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args()
    if args.repeats < 1:
        raise ValueError("repeats must be positive")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    with args.out.open("x", encoding="utf-8") as output:
        def emit(**row):
            print(json.dumps(row, allow_nan=False), file=output, flush=True)

        benchmark(args, emit)


if __name__ == "__main__":
    main()

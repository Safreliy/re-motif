"""Locate Olala tiled/eager numerical differences on historical development windows."""
import argparse
import json
import os
from pathlib import Path

import torch
from torch.nn import functional as F

from .evaluate import make_block, source_config, sync, validate
from .weights import Ranges, sha


def difference(a, b):
    delta = a.float() - b.float()
    return {"different_elements": int((a != b).sum()), "elements": a.numel(),
            "max_abs": float(delta.abs().max()), "squared_error": float(delta.square().sum())}


def expert_comparison(runtime, sample, ids):
    sample = sample.reshape(-1, sample.shape[-1])
    ids = ids.reshape(-1, ids.shape[-1])
    output = {}
    for expert in runtime.experts:
        take = ids.eq(expert).any(dim=-1)
        if not take.any():
            continue
        x = sample[take]
        clipped = runtime.linear(x, expert, "up", tiled=True)
        eager = runtime.linear(x, expert, "up", tiled=False)
        # Both down paths use the same activation to isolate their rounding.
        hidden = eager.relu().square()
        left = runtime.linear(hidden, expert, "down", tiled=True)
        right = runtime.linear(hidden, expert, "down", tiled=False)
        up = difference(clipped, eager)
        down = difference(left, right)
        if up["different_elements"] or down["different_elements"]:
            float_tiled = runtime.forward(x.float(), expert, tiled=True)
            float_eager = runtime.forward(x.float(), expert, tiled=False)
            output[str(expert)] = {"tokens": len(x), "up": up, "down_on_same_hidden": down,
                                   "fp32_full": difference(float_tiled, float_eager)}
    return output


@torch.inference_mode()
def run(args):
    plan, windows = validate(args)
    if plan["split"] != "historical_dev" or plan["arms"]["joint-tiled"] != plan["arms"]["joint-eager"]:
        raise ValueError("This diagnostic requires the sealed historical profile and equal patch weights")
    device = torch.device(args.device)
    torch.backends.cuda.matmul.allow_tf32 = False
    os.environ["HF_MODULES_CACHE"] = str(Path(".hf-modules").resolve())
    source, config = source_config(args.model)
    weights = Ranges(args.ranges)
    embed = weights.get("model.embedding.weight")
    inputs = [F.normalize(F.embedding(torch.tensor(w["tokens"]), embed).to(device), dim=-1)[None]
              for w in windows]
    del embed
    states = [inputs.copy(), inputs.copy()]
    patched = {s["layer"]: s for s in plan["arms"]["joint-tiled"]}
    with args.output.open("x", encoding="utf-8") as raw:
        def emit(row):
            print(json.dumps(row, separators=(",", ":"), allow_nan=False), file=raw, flush=True)

        emit(dict(split=plan["split"], plan_sha256=sha(args.plan), documents_sha256=sha(args.documents),
                  torch=torch.__version__, device=str(device)))
        layers = min(config.num_hidden_layers, args.layers)
        for layer in range(layers):
            spec = patched.get(layer)
            block, route, _ = make_block(source, config, weights, layer, device, spec,
                                         args.plan.parent, tiled=True)
            traces = {}

            def observe(_module, inputs):
                x, gate, ids = inputs
                traces.update(x=x.detach(), gate=gate.detach(), ids=ids.detach())

            handle = block.mlp.experts.register_forward_pre_hook(observe)
            for slot, window in enumerate(windows):
                before = difference(states[0][slot], states[1][slot])
                affected = []
                for mode in (0, 1):
                    route.tiled = mode == 0
                    x = states[mode][slot]
                    position = torch.arange(x.shape[1], device=device)
                    cu, maximum = source._packed_doc_cu_seqlens(position[None], device)
                    traces.clear()
                    states[mode][slot] = block(x, position_ids=position[None], cache_position=position,
                                               cache_params=None, cu_seqlens=cu, max_seqlen=maximum)
                    affected.append(traces.copy())
                a, b = [r["ids"].reshape(-1, r["ids"].shape[-1]) for r in affected]
                row = dict(layer=layer, document=window["doc_id"], block_input=before,
                           block_output=difference(states[0][slot], states[1][slot]),
                           expert_input=difference(affected[0]["x"], affected[1]["x"]),
                           route_weights=difference(affected[0]["gate"], affected[1]["gate"]),
                           tokens=len(a),
                           route_order_mismatch_tokens=int(a.ne(b).any(dim=-1).sum()),
                           route_set_mismatch_tokens=int(a.sort(dim=-1).values.ne(
                               b.sort(dim=-1).values).any(dim=-1).sum()))
                if spec:
                    row["same_input_experts"] = expert_comparison(
                        route.patched.__self__, affected[1]["x"], affected[1]["ids"])
                emit(row)
            handle.remove()
            sync(device)
            del block, route
        emit(dict(status="complete", layers=layers, documents=len(windows)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("documents", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--ranges", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--layers", type=int, choices=range(1, 37), default=36)
    args = parser.parse_args()
    args.freeze = None
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    run(args)


if __name__ == "__main__":
    main()

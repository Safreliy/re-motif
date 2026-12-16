"""Dev-only counterfactuals on a trained C or matched flat checkpoint."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter

import torch

if __package__:
    from .hierarchy import build_graph, mine
else:
    from hierarchy import build_graph, mine


def plan(cfg):
    """Always match affected depths to the hierarchical graph, even on flat."""
    roots = mine(build_graph(cfg.layers, cfg.ports, cfg.blocks))["roots"]
    yield "base", []
    for layer in range(cfg.layers):
        yield "drop", [layer]
    repeated = []
    for node in sorted(set(roots)):
        positions = [i for i, root in enumerate(roots) if node == root]
        if len(positions) > 1:
            repeated.append(positions)
            yield "drop_group", positions
    # Exchange second stages at each pair of corresponding uses.
    pairs = list(zip(repeated[0], reversed(repeated[1]))) if len(repeated) >= 2 else []
    if pairs:
        yield "swap_second", [i for pair in pairs for i in pair]


@torch.no_grad()
def probe(model, evaluate):
    ffn, cfg = model.ffn, model.cfg
    was_training = model.training
    routes = ffn.routes.clone()
    expected = build_graph(cfg.layers, cfg.ports, cfg.blocks, flat=cfg.kind == "flat")
    if cfg.kind not in ("hier", "flat") or routes.tolist() != expected:
        raise ValueError("Expected fixed C or flat routes from the registered design")
    rows, effects = [], {}
    for op, layers in plan(cfg):
        hook = None
        try:
            model.eval()
            if op.startswith("drop"):
                def omit(module, args, output):
                    return torch.zeros_like(output) if args[1] in layers else output
                hook = ffn.register_forward_hook(omit)
            elif op == "swap_second":
                for i, j in zip(layers[::2], layers[1::2]):
                    half = cfg.ports // 2
                    ffn.routes[i, half:] = routes[j, half:]
                    ffn.routes[j, half:] = routes[i, half:]
            row = dict(op=op, layers=layers, routes=ffn.routes.tolist(), **evaluate(model))
        finally:
            if hook is not None:
                hook.remove()
            ffn.routes.copy_(routes)
            model.train(was_training)
        nll = row["nll_sum"] / row["n_tokens"]
        if op == "base":
            base = nll
        delta = nll - base
        row.update(delta_nats=delta, ppl_change_pct=100*math.expm1(delta))
        if op == "drop":
            effects[layers[0]] = delta
        if op == "drop_group":
            row["interaction_nats"] = delta - sum(effects[layer] for layer in layers)
        rows.append(row)
    return rows


def run(ckpt, data, docs, device):
    from model import Config, Model
    from train import evaluate

    if docs < 0:
        raise ValueError("Use --docs 0 for all dev documents")
    state = torch.load(ckpt, map_location="cpu", weights_only=True)
    digest = hashlib.sha256((data/"data.json").read_bytes()).hexdigest()
    cfg = state["config"]
    if digest != state["data_sha256"] or state["step"] != cfg["steps"]:
        raise ValueError("Expected final checkpoint for this dataset")
    model = Model(Config(**dict(cfg["model"], seed=cfg["seed"])))
    model.load_state_dict(state["model"])
    model.to(device)
    amp = cfg.get("bf16", device.startswith("cuda"))
    seq = cfg.get("seq", model.cfg.seq)

    def evaluate_dev(net):
        return evaluate(net, data, "dev", cfg["batch"], seq, device, amp, docs)

    if device.startswith("cuda"):
        torch.cuda.synchronize()
    start = perf_counter()
    rows = probe(model, evaluate_dev)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    return dict(split="dev", limit=docs, device=device, amp=amp, seq=seq,
                elapsed_s=perf_counter()-start, graph=model.graph(), data_sha256=digest,
                seed=cfg["seed"], step=state["step"], rows=rows,
                checkpoint_sha256=hashlib.sha256(ckpt.read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("ckpt", "data", "out"):
        parser.add_argument("--"+flag, type=Path, required=True)
    parser.add_argument("--docs", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    result = run(args.ckpt, args.data, args.docs, args.device)
    with args.out.open("x", encoding="utf8") as file:
        json.dump(result, file, allow_nan=False)
    for row in result["rows"]:
        print(row["op"], row["layers"], row["ppl"], row["ppl_change_pct"])

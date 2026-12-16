"""Dev-only interventions on both children of a completed D checkpoint."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import torch

from train import Config, Model, evaluate


@torch.no_grad()
def probe(ckpt, data, device):
    start = time.perf_counter()
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = state["config"]
    digest = hashlib.sha256((data/"data.json").read_bytes()).hexdigest()
    if state["data_sha256"] != digest or state["step"] != cfg["steps"]:
        raise ValueError("incomplete or wrong dataset")
    lineage = state["evolution"]["lineage"]
    if len(lineage) != 2 or cfg["model"]["kind"] != "evolution":
        raise ValueError("expected two D splits")
    model = Model(Config(**dict(cfg["model"], seed=cfg["seed"]))).to(device)
    original = model.ffn.routes.clone()
    model.load_state_dict(state["model"], strict=True)
    routes = model.ffn.routes
    final = routes.clone()
    for edge in lineage:
        site = edge["site"]
        if original.view(-1)[site].item() != edge["parent"]:
            raise ValueError("ancestry mismatch")
        original.view(-1)[site] = edge["child"]
    if not torch.equal(original, final):
        raise ValueError("wrong final graph")

    def dev():
        return evaluate(model, data, "dev", cfg["batch"], cfg.get("seq", model.cfg.seq),
                        device, cfg.get("bf16", device.startswith("cuda")))

    baseline = dev()
    interventions = []
    for edge in lineage:
        a, b = edge["parent"], edge["child"]
        if (final == a).sum().item() != 2 or (final == b).sum().item() != 1:
            raise ValueError("unexpected address count")
        params = model.ffn.bank.up, model.ffn.bank.down
        old = [p[a].clone() for p in params]
        routes[final == b] = a
        prune = dev()
        for p in params:
            p[a].lerp_(p[b], 1/3)
        merge = dev()
        for p, w in zip(params, old):
            p[a].copy_(w)
        routes[final == a] = b
        swap = dev()
        routes.copy_(final)
        interventions.append(dict(**edge, prune=prune, merge=merge, swap=swap))
    for key, tensor in model.state_dict().items():
        if not torch.equal(tensor.cpu(), state["model"][key]):
            raise ValueError("temporary intervention leaked: " + key)
    return dict(seed=cfg["seed"], steps=cfg["steps"], lr=cfg["lr"], split="dev",
                rule=cfg["evolution"]["rule"], data_sha256=digest, baseline=baseline,
                interventions=interventions, seconds=time.perf_counter()-start)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    results = []
    for seed in (101, 113, 127, 139, 151, 163):
        ckpt = args.root / f"evo_loss_{seed}" / "last.pt"
        result = probe(ckpt, args.data, args.device)
        if result["seed"] != seed or result["rule"] != "loss":
            raise ValueError("wrong checkpoint")
        results.append(result)
        print(seed, result["baseline"]["ppl"], result["seconds"], flush=True)
    with args.out.open("x", encoding="utf8") as stream:
        json.dump(results, stream, allow_nan=False)

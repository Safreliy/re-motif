"""Paired experiments. Run from repository root, see results/tiles/README.md."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn.functional import mse_loss

from nsgraph.composition_controls import DenseControl
from nsgraph.composition_data import make_data
from tile_graph import TileGraph


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf8")
    tmp.replace(path)


def digest(tensors):
    h = hashlib.sha256()
    for t in tensors:
        h.update(t.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def count(model):
    return sum(p.numel() for p in model.parameters())


def build(variant, depth, width, copies, dim, seed):
    torch.manual_seed(seed)
    size = width * dim
    encoder = nn.Linear(32, size)
    decoder = nn.Linear(size, 4)
    graph = TileGraph(depth, width, dim, copies, homogeneous=variant == "homogeneous")
    target = count(graph) + count(encoder) + count(decoder)
    if variant == "dense":
        torch.manual_seed(seed)
        model = DenseControl(32, 4, target)
        return model, model.macs(), dict(hidden_dim=model.hidden_dim, target_params=target)
    if variant == "untied":
        graph = graph.untied()
    elif variant not in ("homogeneous", "shared"):
        raise ValueError(variant)
    model = nn.Sequential(encoder, nn.Unflatten(1, (width, dim)), graph, nn.Flatten(), decoder)
    return model, graph.macs + size * 36, graph.describe()


def probe(model, x, y):
    """Loss gradient in the actual lane slices feeding each successor."""
    graph = model[2]
    out, trace = graph(model[:2](x), return_trace=True)
    grads = torch.autograd.grad(mse_loss(model[3:](out), y), trace)
    edges = []
    for dst, route in enumerate(graph.routes):
        for src, a, b in route:
            if src < 0:
                continue
            norm = grads[src][:, a:b].double().norm().item()
            if not np.isfinite(norm) or norm <= 0:
                raise RuntimeError(f"No signal {src}->{dst}")
            edges.append(dict(src=src, dst=dst, start=a, stop=b, grad_norm=norm))
    if not edges:
        raise RuntimeError("Empty graph")
    return edges


def batches(seed, n, steps, batch_size):
    rng = torch.Generator().manual_seed(seed)
    total = steps * batch_size
    permutations = [torch.randperm(n, generator=rng) for _ in range((total + n - 1) // n)]
    return torch.cat(permutations)[:total].reshape(steps, batch_size)


def run(root, stage, cfg, spec, seed, resume):
    variant, depth, width, copies = spec
    run_id = f"{stage}-{variant}-{depth}x{width}-c{copies}-s{seed}"
    folder = root / run_id
    folder.mkdir(parents=True, exist_ok=True)
    metrics = folder / "metrics.json"
    steps = cfg[stage]["steps"]
    info = dict(run_id=run_id, stage=stage, variant=variant, depth=depth, width=width,
                copies=copies, seed=seed, data_seed=seed, batch_seed=seed + 10000,
                steps=steps, optimizer="Adam", **{k:v for k,v in cfg.items() if k not in ("pilot","main")})
    sources = ["train_tiles.py", "tile_graph.py", "nsgraph/composition_data.py",
               "nsgraph/composition_controls.py"]
    info["source_sha256"] = {s:hashlib.sha256(Path(s).read_bytes()).hexdigest() for s in sources}
    if metrics.exists():
        previous = json.loads(metrics.read_text())
        if resume and all(previous[k] == v for k,v in info.items()):
            return
        raise FileExistsError(metrics)
    print("Starting", run_id, flush=True)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    data = make_data(seed, cfg["n_train"], cfg["n_eval"])
    order = batches(info["batch_seed"], cfg["n_train"], steps, cfg["batch_size"])
    info.update(data_sha256=digest(t for pair in data.values() for t in pair),
                batch_sha256=digest([order]))
    data = {k:(x.cuda(), y.cuda()) for k,(x,y) in data.items()}
    x, y = data["train"]
    order = order.cuda()
    model, macs, desc = build(*spec, cfg["dim"], seed)
    write_json(folder / "graph.json", desc)
    info.update(macs=macs, params=count(model), device=torch.cuda.get_device_name(),
                torch_version=torch.__version__, cuda=torch.version.cuda, numpy=np.__version__,
                python=sys.version, gpu_bytes=torch.cuda.get_device_properties(0).total_memory)
    model.cuda()
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], fused=True)
    initial = [p.detach().clone() for p in model.parameters()]
    if stage == "pilot":
        write_json(folder / "signals.json", probe(model, x[order[0]], y[order[0]]))

    @torch.no_grad()
    def evaluate(split):
        inputs, labels = data[split]
        return mse_loss(model(inputs), labels).item()

    train_s = 0.
    with (folder / "curve.jsonl").open("w", encoding="utf8") as log:
        def record(step, loss):
            val = evaluate("val")
            row = dict(step=step, train_mse=loss, val_mse=val, elapsed_s=train_s)
            print(json.dumps(row, allow_nan=False), file=log, flush=True)
            return val

        info["initial_val_mse"] = record(0, evaluate("train") if len(x) <= 4096 else
                                         evaluate_prefix(model, x, y))
        for lo in range(0, steps, cfg["log_every"]):
            hi = min(steps, lo + cfg["log_every"])
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            losses = []
            for idx in order[lo:hi]:
                opt.zero_grad(set_to_none=True)
                loss = mse_loss(model(x[idx]), y[idx])
                loss.backward()
                opt.step()
                losses.append(loss.detach())
            torch.cuda.synchronize()
            train_s += time.perf_counter() - t0
            val = record(hi, torch.stack(losses).mean().item())
    if stage == "pilot" and val >= info["initial_val_mse"]:
        raise RuntimeError("Pilot validation MSE did not improve")
    delta = {name:(p.detach()-before).double().norm().item()
             for (name,p),before in zip(model.named_parameters(), initial)}
    info.update(train_s=train_s, val_mse=val, test_mse=evaluate("test"), ood_mse=evaluate("ood"),
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                wall_s=time.perf_counter()-start, delta_norm=delta)
    write_json(metrics, info)
    print(run_id, "test", info["test_mse"], "ood", info["ood_mse"], "train_s", train_s, flush=True)


@torch.no_grad()
def evaluate_prefix(model, x, y):
    return mse_loss(model(x[:4096]), y[:4096]).item()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["pilot","main"])
    parser.add_argument("--config", type=Path, default=Path("configs/tiles.json"))
    parser.add_argument("--output", type=Path, default=Path("results/tiles"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.cuda.init()
    config = json.loads(args.config.read_text())
    series = config[args.stage]
    for seed in series["seeds"]:
        if args.seed is None or seed == args.seed:
            for spec in series["runs"]:
                run(args.output, args.stage, config, spec, seed, args.resume)

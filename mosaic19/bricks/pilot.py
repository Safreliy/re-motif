"""Fit and evaluate shared SwiGLU channel groups on captured routed pairs."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random
import time

import torch
from torch.nn import functional as F


def load_capture(path, layer, device):
    capture = torch.load(path, map_location="cpu", weights_only=True)
    if capture["layer"] != layer:
        raise ValueError((path, capture["layer"]))
    for key in ("x", "ids", "p", "y"):
        capture[key] = capture[key].to(device)
    return capture


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def features(x, gate, up):
    return F.silu(F.linear(x, gate)) * F.linear(x, up)


def routes(capture, experts):
    ids = capture["ids"]
    order = ids.flatten().argsort(stable=True)
    counts = ids.flatten().bincount(minlength=experts).tolist()
    return order.split(counts)


def salience(capture, routed, gate, up, down, width):
    x, p = capture["x"], capture["p"].flatten()
    top = capture["ids"].shape[1]
    scores = []
    for i, pairs in enumerate(routed):
        h = features(x[pairs // top], gate[i], up[i]).float()
        energy = (h.square() * p[pairs, None].square()).sum(0)
        scores.append((energy * down[i].float().square().sum(0))
                      .reshape(-1, width).sum(-1))
    return torch.stack(scores)


def allocate(scores, total, cap):
    """Global energy budget with a per-expert cap; stable ties by source ID."""
    available = scores.argsort(dim=1, descending=True, stable=True)[:, :cap]
    order = scores.gather(1, available).flatten().argsort(descending=True, stable=True)
    if not 0 < total <= order.numel():
        raise ValueError("Group budget exceeds capped candidate count")
    index = order[:total]
    experts = index // available.shape[1]
    groups = available.flatten()[index]
    return (experts * scores.shape[1] + groups).tolist()


def channels(ids, width, device):
    return (torch.tensor(ids, device=device, dtype=torch.long)[:, None] * width
            + torch.arange(width, device=device)).flatten()


def by_owner(ids, groups, experts):
    owned = [[] for _ in range(experts)]
    for bank_id, source in enumerate(ids):
        owned[source // groups].append(bank_id)
    return owned


def fit_readout(h, target, p, prior, ridge):
    """Regularized residual least squares in variance-scaled coordinates."""
    if not h.shape[0] or not h.shape[1]:
        return prior
    p = p.float()
    weights = 0.5 + 0.5 * (p / p.square().mean().sqrt().clamp_min(1e-6)).square()
    scale = h.square().mean(0).sqrt().clamp_min(0.01)
    f = h / scale
    weighted = f * weights.sqrt()[:, None]
    residual = target - h @ prior.T
    gram = weighted.T @ weighted
    gram.diagonal().add_(ridge * max(64, h.shape[0]))
    update = torch.linalg.solve(gram, (f * weights[:, None]).T @ residual)
    return (prior + (update / scale[:, None]).T).bfloat16()


def select_foreign(h, residual, p, count, own, width, projection):
    if not count or h.shape[0] < 4:
        return []
    target = residual @ projection
    w = p.square() + 0.25 * p.square().mean()
    weighted = h * w[:, None].sqrt()
    moment = weighted.T @ (target * w[:, None].sqrt())
    score = moment.square().sum(-1) / weighted.square().sum(0).clamp_min(1e-8)
    score = score.reshape(-1, width).sum(-1)
    score[own] = -torch.inf
    return score.argsort(descending=True, stable=True)[:count].tolist()


def fit(capture, routed, weights, sources, width, ridge, slots=0, seed=1901):
    gate, up, down = weights
    experts, full_width, hidden = gate.shape
    top = capture["ids"].shape[1]
    dev = gate.device
    groups = full_width // width
    source_channels = channels(sources, width, dev)
    g = gate.reshape(-1, hidden)[source_channels]
    u = up.reshape(-1, hidden)[source_channels]
    owned = by_owner(sources, groups, experts)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    projection = torch.randn(hidden, 16, generator=generator).to(dev) / hidden**0.5
    maps, priors, readouts = [], [], []
    x, p, y = capture["x"], capture["p"].flatten(), capture["y"].flatten(0, 1)
    for i, pairs in enumerate(routed):
        own = owned[i]
        selection = own.copy()
        h_own = features(x[pairs // top], g[channels(own, width, dev)],
                         u[channels(own, width, dev)]).float()
        prior_own = down[i][:, channels([sources[j] % groups for j in own], width, dev)]
        target = y[pairs].float()
        if slots > len(own) and len(pairs) >= 4:
            all_h = features(x[pairs // top], g, u).float()
            residual = target - h_own @ prior_own.float().T
            selection.extend(select_foreign(all_h, residual, p[pairs],
                                            min(slots - len(own), len(sources) - len(own)),
                                            own, width, projection))
            h = all_h[:, channels(selection, width, dev)]
        else:
            h = h_own
        prior = torch.zeros((hidden, len(selection) * width), device=dev, dtype=g.dtype)
        prior[:, :prior_own.shape[1]] = prior_own
        maps.append(selection)
        priors.append(prior)
        readouts.append(fit_readout(h, target, p[pairs], prior.float(), ridge).to(g.dtype))
    return (g, u, maps, priors, readouts)


def metrics(capture, routed, bank, width, excluded, rare, phase):
    x, p, y = (capture[key] for key in ("x", "p", "y"))
    top, hidden = y.shape[1:]
    pred = torch.zeros_like(y)
    g, u, maps, priors, readouts = bank
    outputs = priors if phase == "initial" else readouts
    for pairs, selection, output in zip(routed, maps, outputs):
        idx = channels(selection, width, x.device)
        values = features(x[pairs // top], g[idx], u[idx])
        pred.reshape(-1, hidden)[pairs] = F.linear(values, output)
    err = pred.float() - y.float()
    err_sq = err.square().sum(-1)
    target_sq = y.float().square().sum(-1)
    # Compute both weighted sums from individual routed outputs.
    ref_sum = (y.float() * p[..., None]).sum(1)
    diff_sum = (pred.float() * p[..., None]).sum(1) - ref_sum
    moe_num, moe_den = diff_sum.square().sum(-1), ref_sum.square().sum(-1)
    rows = torch.stack((err_sq.sum(-1), target_sq.sum(-1), moe_num, moe_den), dim=-1)
    docs = defaultdict(lambda: [0.0] * 4)
    for doc, row in zip(capture["doc"], rows.cpu().tolist()):
        for j, value in enumerate(row):
            docs[str(doc)][j] += value

    def ratio(mask):
        den = target_sq[mask].sum().item()
        return {"nmse": err_sq[mask].sum().item() / den if den else None,
                "pairs": mask.sum().item(), "energy": den}

    ids = capture["ids"]
    totals = rows.sum(0).tolist()
    counts = ids.flatten().bincount(minlength=len(maps))
    expert_num = torch.zeros(len(maps), device=ids.device)
    expert_den = torch.zeros_like(expert_num)
    expert_num.scatter_add_(0, ids.flatten(), err_sq.flatten())
    expert_den.scatter_add_(0, ids.flatten(), target_sq.flatten())
    active = (counts > 0) & (expert_den > 0)
    unique_groups = [
        len({group for i in token for group in maps[i]}) for token in ids.cpu().tolist()
    ]
    naive_groups = [sum(len(maps[i]) for i in token) for token in ids.cpu().tolist()]
    return {
        "expert_nmse": totals[0] / totals[1], "moe_nmse": totals[2] / totals[3],
        "p99_expert_nmse": (expert_num[active] / expert_den[active]).quantile(.99).item(),
        "excluded": ratio(excluded[ids]), "rare_train_le8": ratio(rare[ids]), "docs": docs,
        "mean_naive_groups": sum(naive_groups) / len(unique_groups),
        "mean_unique_groups": sum(unique_groups) / len(unique_groups),
    }


def payload(bank):
    g, u, maps, _, down = bank
    size = lambda value: value.numel() * value.element_size()
    # CSR with uint16 (group IDs) and int32 (offsets and artifact metadata).
    return {"gate": size(g), "up": size(u), "down": sum(map(size, down)),
            "indices_uint16": 2 * sum(map(len, maps)), "offsets_int32": 4 * (len(maps) + 1),
            "header_int32": 4 * 5}


def paired_ci(candidate, control):
    docs = sorted(candidate.keys())
    rng = random.Random(1919)
    deltas = []
    for _ in range(2000):
        sample = rng.choices(docs, k=len(docs))
        den = sum(candidate[doc][3] for doc in sample)
        if den:
            deltas.append(sum(candidate[doc][2] - control[doc][2] for doc in sample) / den)
    deltas.sort()
    if deltas:
        return [deltas[int((len(deltas) - 1) * q)] for q in (.025, .975)]
    return None


@torch.no_grad()
def experiment(train, evaluate, weights, width, pool, slots, seed, ridge):
    experts, full_width, hidden = weights[0].shape
    device = weights[0].device
    train_routes = routes(train, experts)
    scores = salience(train, train_routes, *weights, width)
    own = allocate(scores, pool, slots)
    owners = by_owner(own, full_width // width, experts)
    excluded = torch.tensor([not ids for ids in owners], device=device)
    rare = torch.tensor([len(pairs) <= 8 for pairs in train_routes], device=device)
    result = {}
    shared_groups_for_d = sum(
        min(slots, len(own)) if len(pairs) >= 4 else len(ids)
        for pairs, ids in zip(train_routes, owners)
    )
    gd_bytes = width * hidden * weights[0].element_size()
    shared_total = (2 * pool + shared_groups_for_d) * gd_bytes + 2 * shared_groups_for_d
    private_groups = shared_total // (3 * gd_bytes + 2)
    private = allocate(scores, private_groups, full_width // width)
    eval_routes = {split: routes(capture, experts) for split, capture in evaluate.items()}
    for name, sources, shared_slots in (
        ("shared", own, slots), ("own_only", own, 0), ("private_matched", private, 0)
    ):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        bank = fit(train, train_routes, weights, sources, width, ridge, shared_slots, seed)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        info = {"fit_s": time.perf_counter() - start, "payload": payload(bank),
                "groups": len(sources), "maps": bank[2], "sources": sources,
                "metrics": {}}
        info["bytes"] = sum(info["payload"].values())
        if device.type == "cuda":
            info["fit_peak_allocated"] = torch.cuda.max_memory_allocated(device)
            info["fit_peak_reserved"] = torch.cuda.max_memory_reserved(device)
        for split, capture in evaluate.items():
            info["metrics"][split] = {
                phase: metrics(capture, eval_routes[split], bank, width, excluded, rare, phase)
                for phase in ("initial", "ridge")
            }
        result[name] = info
        del bank
    for control in ("own_only", "private_matched"):
        result["shared"].setdefault("paired_dev_moe_delta_ci95", {})[control] = paired_ci(
            result["shared"]["metrics"]["dev"]["ridge"]["docs"],
            result[control]["metrics"]["dev"]["ridge"]["docs"],
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layer", type=int, required=True)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--model", type=Path, default=Path("model"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--width", type=int, default=16)
    parser.add_argument("--pool", type=int, default=1008)
    parser.add_argument("--slots", type=int, default=8)
    parser.add_argument("--seed", type=int, default=1901)
    parser.add_argument("--ridge", type=float, default=0.2)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    from mosaic19.model19 import load_experts

    names = ("train", "calibration", "dev")
    paths = {split: args.data / f"L{args.layer:02d}_{split}.pt" for split in names}
    captures = {split: load_capture(path, args.layer, args.device)
                for split, path in paths.items()}
    documents = {split: set(cap["doc"]) for split, cap in captures.items()}
    if any(documents[a] & documents[b] for i, a in enumerate(names) for b in names[i + 1:]):
        raise ValueError("Document IDs overlap between splits")
    weights = load_experts(args.model, args.layer, device=args.device)
    result = experiment(captures.pop("train"), captures, weights, args.width, args.pool,
                        args.slots, args.seed, args.ridge)
    summary = {"config": vars(args), "inputs_sha256": {n: sha256(p) for n, p in paths.items()},
               "torch": torch.__version__, "variants": result,
               "filename": Path(__file__).name, "code_sha256": sha256(Path(__file__))}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    output = args.out.with_suffix(".partial")
    output.write_text(json.dumps(summary, default=str, allow_nan=False), encoding="utf-8")
    output.replace(args.out)


if __name__ == "__main__":
    main()

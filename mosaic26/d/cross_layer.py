"""Fit a physically shared Olala RVQ dictionary across different layer inputs."""
import argparse
import json
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from .codec import MATRIX_ROLES, Runtime, fit_q4_rvq, fit_rvq, save_rvq
from .fit import CAPTURES, LAYERS, capture, fit_summary, measure, select
from .weights import HEADER_SHA, MODEL_BYTES, Ranges, sha


class LayerMatrices:
    def __init__(self, tensors, device):
        self.tensors = tensors
        self.device = device

    def __getitem__(self, index):
        layer, expert = divmod(index, 256)
        return self.tensors[layer][expert].to(self.device)


def signatures(weights, captures, masks, ids):
    probes = []
    for layer in LAYERS:
        selected = captures[layer]["x"][masks[layer]].float()
        probe = selected[::max(1, len(selected) // 24)][:24]
        probe = probe / probe.square().mean().sqrt().clamp_min(1e-10)
        probes.append(probe)
    common = torch.cat(probes)
    up, down = weights
    values = torch.stack([F.linear(F.linear(common, up[e].float()).relu().square(), down[e].float()).flatten()
                          for e in ids])
    basis = F.normalize(values, dim=-1)
    return (basis @ basis.T).cpu()


def choose_groups(ids, similarity, size):
    remaining = set(range(len(ids)))
    groups = []
    while remaining:
        pivot = min(remaining)
        group = [pivot]
        remaining.remove(pivot)
        counter = {layer: 0 for layer in LAYERS}
        counter[ids[pivot] // 256] += 1
        for _ in range(size - 1):
            if not remaining:
                break
            next_id = min(remaining, key=lambda x: (
                counter[ids[x] // 256], -float(similarity[pivot, x]), ids[x]
            ))
            remaining.remove(next_id)
            group.append(next_id)
            counter[ids[next_id] // 256] += 1
        groups.append([ids[key] for key in group])
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ranges", type=Path, required=True)
    parser.add_argument("--captures", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--size", type=int, choices=(16, 64, 256), required=True)
    parser.add_argument("--group-size", type=int, choices=(16, 32, 48), required=True)
    parser.add_argument("--base", choices=("rvq", "q4"), default="rvq")
    parser.add_argument("--seed", type=int, default=2501)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    started = time.monotonic()
    device = torch.device(args.device)
    args.output.mkdir(parents=True, exist_ok=True)
    name = "cross-q4" if args.base == "q4" else "cross"
    path = args.output / f"{name}-{args.size}-{args.group_size}-{args.seed}.pt"
    metrics = path.with_suffix(".json")
    if path.exists() or metrics.exists():
        raise FileExistsError(path)
    ranges = Ranges(args.ranges)
    native = {layer: ranges.expert_pair(layer) for layer in LAYERS}
    weights = tuple(LayerMatrices({layer: pair[role] for layer, pair in native.items()}, device)
                    for role in range(len(MATRIX_ROLES)))
    capture_paths = {layer: args.captures / filename for layer, filename in zip(LAYERS, CAPTURES, strict=True)}
    captures = {layer: capture(file, device) for layer, file in capture_paths.items()}
    masks, frequency, selected = {}, {}, {}
    for layer in LAYERS:
        mask, freq, _, typical, rare = fit_summary(captures[layer], len(native[layer][0]))
        masks[layer] = mask
        frequency[layer] = freq
        selected[layer] = select(layer, args.size, len(native[layer][0]), typical, rare)
    ids = [layer * 256 + expert for layer in LAYERS for expert in selected[layer]]
    similarity = signatures(weights, captures, masks, ids)
    groups = choose_groups(ids, similarity, args.group_size)
    if args.base == "q4":
        payload = fit_q4_rvq(weights, groups, "cross-layer-q4", args.seed, 10, 8192)
    else:
        payload = fit_rvq(weights, groups, [], "cross-layer", args.seed)
    payload.update(schema=1, layer_expert_ids=selected)
    ledger = save_rvq(payload, path)
    del payload
    outcomes = {}
    consumers = {}
    for layer in LAYERS:
        runtime = Runtime(path, device, layer=layer)
        outcomes[layer] = measure(runtime, captures[layer], selected[layer], frequency[layer])
        outcomes[layer]["resident_tensor_bytes"] = runtime.bytes
        for book, ids in runtime.book_consumers.items():
            consumers.setdefault(book, {}).update({layer: ids})
    genuinely_shared = sum(len(uses) > 1 for uses in consumers.values())
    if not genuinely_shared:
        raise ValueError("No learned dictionary is consumed by multiple layers")
    removed = len(LAYERS) * args.size * sum(w[0].nbytes for w in native[0])
    rows = dict(layers=list(LAYERS), layer_expert_ids=selected, groups=groups,
                shared_book_count=genuinely_shared, total_book_count=len(consumers), book_consumers=consumers,
                group_size=args.group_size, base=args.base, seed=args.seed,
                header_sha256=HEADER_SHA, artifact_sha256=sha(path),
                capture_sha256={layer: sha(file) for layer, file in capture_paths.items()},
                verified_ranges={path.name: sha for path, sha in ranges.verified.items()},
                native_weight_bytes=removed, modeled_model_file_bytes=MODEL_BYTES - removed + ledger["artifact_bytes"],
                by_layer=outcomes, seconds=time.monotonic()-started, **ledger)
    temporary = metrics.with_suffix(".tmp")
    temporary.write_text(json.dumps(rows, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(metrics)
    print(json.dumps({layer: row["cal_mix_nmse"] for layer, row in outcomes.items()}), flush=True)


if __name__ == "__main__":
    main()

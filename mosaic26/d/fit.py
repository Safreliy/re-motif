"""Fit and reload a resumable Olala scale-study candidate on historical captures."""
import argparse
import json
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from .codec import MATRIX_ROLES, Runtime, fit_q4_rvq, fit_rvq, scalar, save_rvq, tensor_bytes, unpack_rows
from .weights import HEADER_SHA, MODEL_BYTES, Ranges, sha

FIT_DOCS = (4, 5, 6, 7, 8)
CAL_DOCS = (9, 10)
FIRST_PANEL = (143, 72, 83, 64)
LAYERS = (0, 18, 35)
CAPTURES = ("L00-train.pt", "L35-train-main-L18.pt", "L35-train-main.pt")
MODES = ("shared", "private", "late", "shared-id", "q4-fit", "q5", "q4rvq", "q4rvq-private", "q4-func", "guarded")


def capture(path, device):
    tensors = torch.load(path, weights_only=True, mmap=True)
    names = ("x", "ids", "route", "expert_y", "doc_id")
    return {name: tensors[name].to(device) for name in names}


def fit_summary(data, count):
    docs = data["doc_id"]
    fit = torch.isin(docs, docs.new_tensor(FIT_DOCS))
    active = data["route"].ne(0)
    ids = data["ids"].long()
    frequency = ids[fit][active[fit]].bincount(minlength=count)
    support = torch.stack([ids[docs == doc][active[docs == doc]].bincount(minlength=count) > 0
                           for doc in FIT_DOCS]).sum(dim=0)
    typical = sorted(range(count), key=lambda e: (-int(frequency[e]), e))
    rare = sorted((e for e in range(count) if frequency[e] >= 8 and support[e] >= 2),
                  key=lambda e: (int(frequency[e]), e))
    return fit, frequency.tolist(), support.tolist(), typical, rare


def select(layer, size, count, typical, rare):
    if size == count:
        return list(range(count))
    if layer == 0:
        selected = list(FIRST_PANEL)
    else:
        selected = typical[:2]
        selected += [e for e in rare if e not in selected][:2]
        selected = list(dict.fromkeys(selected + typical))[:4]
    target_rare = size // 4
    selected += [e for e in rare if e not in selected][:target_rare]
    return list(dict.fromkeys(selected + typical))[:size]


def by_function(weights, data, fit, selected, maximum):
    """Probe each expert on the same fit inputs and form balanced groups."""
    positions = torch.where(fit)[0]
    if not len(positions):
        raise ValueError("Capture has no fit rows")
    probe = data["x"][positions[::max(1, len(positions) // 64)][:64]].float()
    up, down = weights
    functions = torch.stack([
        F.linear(F.linear(probe, up[e].float()).relu().square(), down[e].float()).flatten()
        for e in selected
    ])
    signatures = F.normalize(functions, dim=1)
    similarity = (signatures @ signatures.T).cpu()
    left = list(range(len(selected)))
    groups = []
    while left:
        pivot = left[0]
        closest = sorted(left[1:], key=lambda j: (-float(similarity[pivot, j]), selected[j]))
        group = [pivot, *closest[:maximum-1]]
        left = [j for j in left if j not in group]
        groups.append([selected[j] for j in group])
    return groups


def late_candidates(weights, data, fit, groups, support, fraction=0.25):
    """Rank candidates by disagreement with the group's mean function on fit routes."""
    up, down = weights
    disagreement = {}
    for group in groups:
        for e in group:
            rows, _ = torch.where((data["ids"] == e) & data["route"].ne(0) & fit[:, None])
            if not len(rows) or support[e] < 2:
                continue
            x = data["x"][rows[:64]].float()
            outputs = [F.linear(F.linear(x, up[j].float()).relu().square(), down[j].float()) for j in group]
            target = outputs[group.index(e)]
            rest = [output for j, output in zip(group, outputs, strict=True) if j != e]
            if rest:
                mean = torch.stack(rest).mean(dim=0)
                disagreement[e] = float((target - mean).square().sum() / target.square().sum().clamp_min(1e-20))
    chosen = sorted(disagreement, key=lambda e: (-disagreement[e], e))
    return chosen[:max(1, int(sum(map(len, groups)) * fraction))], disagreement


def fit_q4_scales(matrices, data, selected, fit, seed, steps):
    """Tune stored Q4 scales on fit routed outputs, holding the packed codes fixed."""
    for e in selected:
        rows, slots = torch.where(data["ids"].eq(e) & data["route"].ne(0) & fit[:, None])
        if len(rows) < 8:
            continue
        x = data["x"][rows].float()
        y = data["expert_y"][rows, slots].float()
        gate = data["route"][rows, slots].float().square()
        roles = [matrices[f"{e}/{role}"] for role in MATRIX_ROLES]
        scales = [item["scale"].to(x.device).float() for item in roles]
        values = [(unpack_rows(item["indices"].to(x.device), 4).float() - 8).reshape(
                    *scale.shape, item["block"]) for item, scale in zip(roles, scales, strict=True)]
        delta = [torch.zeros_like(scale, requires_grad=True) for scale in scales]
        optimizer = torch.optim.Adam(delta, lr=0.005)
        generator = torch.Generator(device=x.device).manual_seed(seed + e)

        def predict(inputs):
            weights = [(value * (scale * change.exp().clamp(0.9, 1.1))[..., None]).flatten(1)
                       for value, scale, change in zip(values, scales, delta, strict=True)]
            return F.linear(F.linear(inputs, weights[0]).relu().square(), weights[1])

        def loss(index):
            error = (predict(x[index]) - y[index]).square().sum(dim=-1)
            energy = y[index].square().sum(dim=-1)
            return (error * gate[index]).sum() / (energy * gate[index]).sum().clamp_min(1e-20)

        full = torch.arange(len(x), device=x.device)
        with torch.no_grad():
            initial = float(loss(full))
        for _ in range(steps):
            sample = torch.randint(len(x), (min(len(x), 64),), generator=generator, device=x.device)
            target = loss(sample)
            optimizer.zero_grad(set_to_none=True)
            target.backward()
            optimizer.step()
        with torch.no_grad():
            if float(loss(full)) < initial:
                for item, base, change in zip(roles, scales, delta, strict=True):
                    item["scale"] = (base * change.exp().clamp(0.9, 1.1)).half().cpu()


@torch.inference_mode()
def measure(runtime, data, selected, frequency):
    mask = torch.isin(data["doc_id"], data["doc_id"].new_tensor(CAL_DOCS))
    docs = data["doc_id"][mask]
    x, ids, route, target = (data[key][mask] for key in ("x", "ids", "route", "expert_y"))
    mix_error = torch.zeros_like(x, dtype=torch.float32)
    mix_target = torch.zeros_like(mix_error)
    needles = torch.isin(ids, ids.new_tensor(selected)) & route.ne(0)
    per_expert = []
    parity_errors = []
    active_counts = ids[needles].long().bincount(minlength=len(frequency)).tolist()
    used = [e for e in selected if active_counts[e]]
    rare = sorted(used, key=lambda e: (frequency[e], e))
    frequent = sorted(used, key=lambda e: (-frequency[e], e))
    parity_ids = set(dict.fromkeys([*rare[:3], *frequent[:3]]))
    for e in selected:
        rows, slots = torch.where(needles & ids.eq(e))
        if not len(rows):
            per_expert.append(dict(expert=e, fit_routes=frequency[e], routes=0, documents=[]))
            continue
        direct = runtime.forward(x[rows], e, tiled=False)
        if e in parity_ids:
            tiled = runtime.forward(x[rows], e, tiled=True)
            difference = tiled.float() - direct.float()
            parity_errors.append(dict(expert=e, routes=len(rows), max_abs=float(difference.abs().max()),
                                      max_reference=float(direct.float().abs().max()),
                                      equal=torch.equal(tiled, direct)))
            torch.testing.assert_close(tiled, direct, atol=1e-5, rtol=2e-2)
        truth = target[rows, slots].float()
        diff = direct.float() - truth
        gate = route[rows, slots].float()
        mix_target.index_add_(0, rows, truth * gate[:, None])
        mix_error.index_add_(0, rows, diff * gate[:, None])
        rows_by_doc = []
        for doc in CAL_DOCS:
            present = docs[rows].eq(doc)
            rows_by_doc.append(dict(doc=doc, routes=int(present.sum()),
                                    sse=float(diff[present].square().sum()),
                                    energy=float(truth[present].square().sum()),
                                    route_sse=float((diff[present] * gate[present, None]).square().sum()),
                                    route_energy=float((truth[present] * gate[present, None]).square().sum())))
        per_expert.append(dict(expert=e, fit_routes=frequency[e], routes=len(rows), documents=rows_by_doc))
    documents = []
    for doc in CAL_DOCS:
        present = docs.eq(doc)
        documents.append(dict(doc=doc, tokens=int(present.sum()), routes=int(needles[present].sum()),
                              all_routes=int(route[present].ne(0).sum()),
                              sse=float(mix_error[present].square().sum()),
                              energy=float(mix_target[present].square().sum())))
    energy = sum(row["energy"] for row in documents)
    return dict(cal_mix_nmse=sum(row["sse"] for row in documents) / energy if energy else None,
                documents=documents, by_expert=per_expert, parity=parity_errors)


def train(args):
    started = time.monotonic()
    device = torch.device(args.device)
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"L{args.layer:02d}-{args.size}-{args.mode}-{args.seed}.pt"
    metrics = path.with_suffix(".json")
    if metrics.exists() or path.exists():
        raise FileExistsError(path)
    ranges = Ranges(args.ranges)
    weights = tuple(w.to(device) for w in ranges.expert_pair(args.layer))
    data = capture(args.capture, device)
    fit, frequency, support, typical, rare = fit_summary(data, len(weights[0]))
    selected = select(args.layer, args.size, len(weights[0]), typical, rare)
    guarded = [e for e in selected if frequency[e] <= args.guard_routes] if args.mode == "guarded" else []
    group_size = min(args.group_size, len(selected))
    if args.mode == "shared-id":
        ordered = sorted(selected)
        groups = [ordered[i:i+group_size] for i in range(0, len(ordered), group_size)]
    elif args.mode in ("private", "q4-fit", "q5", "q4rvq-private", "q4-func"):
        groups = [[e] for e in selected]
    else:
        eligible = [e for e in selected if e not in guarded]
        groups = by_function(weights, data, fit, eligible, group_size) if eligible else []
    late, disagreement = (late_candidates(weights, data, fit, groups, support)
                          if args.mode == "late" else ([], {}))
    if args.mode in ("q4-fit", "q5", "q4-func"):
        bits = 5 if args.mode == "q5" else 4
        payload = {"mode": args.mode, "matrices": {
            f"{e}/{role}": scalar(weight[e], bits)
            for role, weight in zip(MATRIX_ROLES, weights, strict=True) for e in selected
        }}
        if args.mode == "q4-func":
            fit_q4_scales(payload["matrices"], data, selected, fit, args.seed, args.functional_steps)
    elif args.mode.startswith("q4rvq"):
        payload = fit_q4_rvq(weights, groups, args.mode, args.seed, args.iterations, args.samples)
    else:
        payload = fit_rvq(weights, groups, late, args.mode, args.seed, args.iterations, args.samples)
    if args.mode == "guarded":
        for matrix in payload["matrices"].values():
            matrix.pop("gain")
            matrix["residual_present"] = torch.ones(len(matrix["scale"]), dtype=torch.bool)
        for e in guarded:
            for role, weight in zip(MATRIX_ROLES, weights, strict=True):
                payload["matrices"][f"{e}/{role}"] = scalar(weight[e], 5)
    payload.update(layer=args.layer, expert_ids=selected, schema=1)
    reference = args.cap_from.stat().st_size if args.cap_from else None
    if args.mode in ("q4-fit", "q5", "q4-func", "guarded"):
        if reference is not None:
            raise ValueError("Scalar and guarded programs use their physical file sizes")
        temporary = path.with_suffix(".tmp")
        torch.save(payload, temporary)
        temporary.replace(path)
        storage = dict(artifact_bytes=path.stat().st_size, tensor_bytes=tensor_bytes(payload))
    else:
        storage = save_rvq(payload, path, reference)
    fit_seconds = time.monotonic() - started
    del payload
    runtime = Runtime(path, device)
    outcomes = measure(runtime, data, selected, frequency)
    replaced = len(selected) * sum(w[0].nbytes for w in weights)
    ledger = dict(layer=args.layer, size=args.size, mode=args.mode, seed=args.seed, groups=groups,
                  late=late, disagreement=disagreement, expert_ids=selected, fit_routes=frequency,
                  book_consumers=runtime.book_consumers,
                  guarded_experts=guarded, guard_routes=args.guard_routes,
                  fit_document_support=support, header_sha256=HEADER_SHA, capture_sha256=sha(args.capture),
                  native_weight_bytes=replaced, original_model_file_bytes=MODEL_BYTES,
                  modeled_model_file_bytes=MODEL_BYTES - replaced + storage["artifact_bytes"],
                  verified_ranges={path.name: digest for path, digest in ranges.verified.items()},
                  artifact_sha256=sha(path), cap_source_sha256=sha(args.cap_from) if args.cap_from else None,
                  cap_source_bytes=reference, fit_seconds=fit_seconds,
                  wall_seconds=time.monotonic() - started, device=str(device), **storage, **outcomes)
    temporary = metrics.with_suffix(".tmp")
    temporary.write_text(json.dumps(ledger, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(metrics)
    print(json.dumps({key: ledger[key] for key in ("layer", "size", "mode", "artifact_bytes",
                                                     "cal_mix_nmse", "wall_seconds")}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ranges", type=Path, required=True)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--layer", type=int, choices=LAYERS, required=True)
    parser.add_argument("--size", type=int, choices=(4, 16, 64, 256), required=True)
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--seed", type=int, default=2501)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--samples", type=int, default=8192)
    parser.add_argument("--functional-steps", type=int, default=12)
    parser.add_argument("--guard-routes", type=int, default=32)
    parser.add_argument("--group-size", type=int, choices=(4, 8, 16, 32), default=16)
    parser.add_argument("--cap-from", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    train(args)


if __name__ == "__main__":
    main()

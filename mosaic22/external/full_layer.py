"""One-layer streaming experiment with exact activation replay and no weight copies."""
from collections import Counter
from dataclasses import dataclass
import hashlib
from time import perf_counter
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .codec import codec
from .layout import equal_bytes, RepairTensor
from .partial import capture, expert, tensor_binding

ROLES = ("gate", "up", "down")
MATRICES = [
    (expert_id, role, (512, 2048) if role < 2 else (2048, 512))
    for expert_id in range(256) for role in range(3)
]
REPAIR_FIELDS = (
    RepairTensor("gate", (30, 2048), 4), RepairTensor("up", (30, 2048), 4),
    RepairTensor("down", (30, 2048), 4), RepairTensor("links", (256, 8), 2),
    RepairTensor("coef", (256, 8), 4), RepairTensor("mask", (256, 8), 1),
)


@dataclass
class Study:
    traces: list
    x: torch.Tensor
    ids: torch.Tensor
    p: torch.Tensor
    outputs: dict
    digests: dict


def content_sha(value):
    array = value.detach().contiguous().view(torch.uint8).cpu().numpy()
    return hashlib.sha256(array).hexdigest()


def read_expert(store, layer, expert_id, promoted, packers, hashers, payloads, device, cache=None):
    from mosaic19.model19 import BASE, dequant
    prefix = f"{BASE}layers.{layer}.mlp.experts.{expert_id}."
    teacher, base, mixed = [], [], []
    for role, q5_count in zip(ROLES, promoted, strict=True):
        key = f"{prefix}{role}_proj.weight"
        weight = dequant(store.get(key), store.get(key + "_scale_inv")).float()
        expected = (2048, 512) if role == "down" else (512, 2048)
        if tuple(weight.shape) != expected:
            raise RuntimeError(f"Unexpected expert projection dimensions: layer {layer}, expert {expert_id}, {role}")
        blocks = weight.numpy().reshape(-1, 32)
        pack4, unpack4 = packers["Q4_0"]
        pack5, unpack5 = packers["Q5_0"]
        q4 = pack4(blocks)
        q5 = pack5(blocks[:q5_count]) if q5_count else None
        hashers["q4_0"].update(q4.tobytes())
        hashers["mixed_equal"].update(q5.tobytes() if q5_count else b"")
        hashers["mixed_equal"].update(q4[q5_count:].tobytes())
        payloads["q4_0"] += q4.nbytes
        payloads["mixed_equal"] += (q5.nbytes if q5_count else 0) + q4[q5_count:].nbytes
        if cache is not None:
            cache[(expert_id, role)] = (q4, q5, tuple(weight.shape), q5_count)
        if device is not None:
            teacher.append(weight.to(device))
            decoded = unpack4(q4)
            base.append(torch.from_numpy(decoded.reshape(weight.shape)).to(device))
            alt = np.concatenate((unpack5(q5), decoded[q5_count:])) if q5_count else decoded
            mixed.append(torch.from_numpy(alt.reshape(weight.shape)).to(device))
    return teacher, base, mixed


def encode_layer(store, layer, traces, device, experts=256, cache=None):
    if not 1 <= experts <= 256:
        raise ValueError("Invalid tile size")
    matrix_scope = MATRICES[:3 * experts]
    sizes = equal_bytes(layer, matrix_scope, REPAIR_FIELDS) if experts == 256 else None
    promotions = sizes["mixed_equal"]["q5_promoted_blocks"] if sizes else 0
    blocks_per_matrix = 512 * 2048 // 32
    total_blocks = len(matrix_scope) * blocks_per_matrix
    x = torch.cat([row[0].cpu() for row in traces])
    ids = torch.cat([row[1].cpu() for row in traces])
    p = torch.cat([row[2].cpu() for row in traces])
    digests = {name: hashlib.sha256() for name in ("q4_0", "mixed_equal")}
    payloads = Counter()
    packers = {name: codec(name) for name in ("Q4_0", "Q5_0")}
    output = {name: torch.zeros((*ids.shape, x.shape[-1]), dtype=torch.float32)
              for name in ("teacher", "q4_0", "mixed_equal")}
    selected_counts = torch.bincount(ids.flatten(), minlength=256)
    tick = perf_counter()
    for expert_id in range(experts):
        begins = [blocks_per_matrix * (3 * expert_id + role) for role in range(3)]
        promote = [promotions * (j + blocks_per_matrix) // total_blocks - promotions * j // total_blocks
                   for j in begins]
        hits = int(selected_counts[expert_id])
        weights = read_expert(store, layer, expert_id, promote, packers, digests, payloads,
                              device if hits else None, cache)
        if hits:
            token, slot = torch.where(ids == expert_id)
            active = x[token].to(device)
            for name, matrices in zip(output, weights, strict=True):
                output[name][token, slot] = expert(active, matrices).cpu()
    if sizes is not None:
        for name, count in payloads.items():
            if count != sizes[name]["quant_payload_bytes"]:
                raise RuntimeError("Observed upstream quant payload disagrees with exact byte layout")
    return Study(traces, x, ids, p, output, {name: d.hexdigest() for name, d in digests.items()}), {
        "layer": layer, "encoded_experts": experts, "routed_experts": int(selected_counts.ne(0).sum()),
        "validated_matrices": 3 * experts,
        "q4_bytes_observed": payloads["q4_0"], "mixed_bytes_observed": payloads["mixed_equal"],
        "serialization": sizes, "encode_and_active_forward_s": perf_counter() - tick,
    }


class Dictionary(nn.Module):
    def __init__(self, ranked, device, shared):
        super().__init__()
        self.gate = nn.Parameter(torch.randn(30, 2048, device=device) * 0.02)
        self.up = nn.Parameter(torch.randn(30, 2048, device=device) * 0.02)
        self.down = nn.Parameter(torch.zeros(30, 2048, device=device))
        self.coef = nn.Parameter(torch.ones(256, 8, device=device))
        mask = torch.zeros(256, 8, dtype=torch.uint8, device=device)
        links = torch.zeros(256, 8, dtype=torch.int16, device=device)
        if not shared:
            for slot, expert_id in enumerate(ranked[:30]):
                links[expert_id, 0] = slot
                mask[expert_id, 0] = 1
        self.register_buffer("links", links)
        self.register_buffer("mask", mask)

    @torch.no_grad()
    def assign_shared_links(self, data, ranked):
        _, all_ids, _, _ = data
        relevance = torch.zeros(256, 30, dtype=torch.float64)
        for part in torch.arange(len(all_ids)).split(256):
            x, ids, p, residual = minibatch(data, part, self.gate.device)
            activity = (F.silu(x.float() @ self.gate.T) * (x.float() @ self.up.T)).abs()
            score = activity * residual.square().mean(1).sqrt()[:, None] * p.square()[:, None]
            relevance.index_add_(0, ids.cpu(), score.cpu().double())
        for expert_id in ranked:
            top = torch.argsort(relevance[expert_id], descending=True, stable=True)[:8]
            self.links[expert_id].copy_(top.to(self.links.device, dtype=torch.int16))
            self.mask[expert_id].fill_(1)

    def forward(self, x, ids):
        index = self.links[ids].long()
        expanded = x.float().unsqueeze(2)
        mid = F.silu(torch.bmm(self.gate[index], expanded).squeeze(2))
        mid = mid * torch.bmm(self.up[index], expanded).squeeze(2)
        score = mid * self.mask[ids] * self.coef[ids]
        return torch.bmm(score.unsqueeze(1), self.down[index]).squeeze(1)


def routed_rows(study, start, stop):
    x = study.x[start:stop]
    ids = study.ids[start:stop]
    p = study.p[start:stop].flatten().float()
    residual = study.outputs["teacher"][start:stop] - study.outputs["q4_0"][start:stop]
    return x, ids.flatten(), p, residual.flatten(0, 1)


def minibatch(data, take, device):
    x, ids, p, residual = data
    assign = torch.div(take, len(ids) // len(x), rounding_mode="floor")
    return x[assign].to(device), ids[take].to(device), p[take].to(device), residual[take].to(device)


def train(study, train_end, validation_end, device, shared, seed=2202):
    learn = routed_rows(study, 0, train_end)
    validation = routed_rows(study, train_end, validation_end)
    counts = torch.bincount(learn[1], minlength=256).tolist()
    ranked = sorted((i for i in range(256) if counts[i]), key=lambda i: (-counts[i], i))
    torch.manual_seed(seed)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    model = Dictionary(ranked, device, shared)
    if shared:
        model.assign_shared_links(learn, ranked)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    best, best_score, selected = None, float("inf"), None
    history = []

    def loss(data, take):
        x, idx, p, residual = minibatch(data, take, device)
        delta = (model(x, idx) - residual) * p[:, None]
        return delta.square().sum(), p.square().sum().clamp_min(1e-8)

    for step in range(1, 65):
        take = torch.randint(len(learn[1]), (128,), generator=generator)
        err, norm = loss(learn, take)
        optimizer.zero_grad(set_to_none=True)
        (err / norm).backward()
        optimizer.step()
        if step in (16, 32, 64):
            with torch.no_grad():
                scores = [loss(validation, part) for part in torch.arange(len(validation[1])).split(256)]
                value = float(sum(x[0] for x in scores) / sum(x[1] for x in scores))
            history.append({"step": step, "validation_weighted_residual": value})
            if value < best_score:
                best = {k: v.detach().clone() for k, v in model.state_dict().items()}
                selected, best_score = step, value

    if best is None:
        raise RuntimeError("No valid layer checkpoint")
    model.load_state_dict(best)
    buffers = {name: {"sha256": content_sha(tensor), "bytes": tensor.nbytes,
                      "shape": list(tensor.shape), "dtype": str(tensor.dtype)}
               for name, tensor in model.state_dict().items()}
    active = model.mask.bool()
    return model.eval().requires_grad_(False), {
        "selected_step": selected, "updates": 64, "validation": history,
        "active_private_experts": ranked[:30] if not shared else None,
        "active_expert_rows": int(active.any(dim=1).sum()), "active_edge_slots": int(active.sum()),
        "active_unique_channels": model.links[active].unique().numel(),
        "repair_tensors": buffers, "actual_mac_per_route": 8 * 3 * 2048,
        "useful_mac_per_channel": 3 * 2048,
    }


class ReplayRouted(nn.Module):
    def __init__(self, trace, output):
        super().__init__()
        self.trace = trace
        self.output = output

    def forward(self, x, ids, p):
        if not all(torch.equal(a, b) for a, b in zip(self.trace, (x, ids, p), strict=True)):
            raise RuntimeError("Layer activation/routing/probability changed before full-network substitution")
        return self.output.to(x)


@torch.no_grad()
def mix_arms(target, study, start, stop, shared, private, pruned):
    p = study.p[start:stop].float()
    routes = study.ids[start:stop]
    expected = study.outputs["teacher"][start:stop]
    q4 = study.outputs["q4_0"][start:stop]
    mixed = study.outputs["mixed_equal"][start:stop]
    removed = torch.isin(routes, torch.tensor(pruned, dtype=routes.dtype))
    data = routed_rows(study, start, stop)

    def repair(model):
        values = []
        active = model.mask.ne(0).any(1).cpu()[routes]
        for part in torch.arange(routes.numel()).split(256):
            x, ids, _, _ = minibatch(data, part, target.device)
            values.append(model(x, ids).cpu())
        return q4 + torch.cat(values).reshape_as(q4), active

    corrected, shared_active = repair(shared)
    own, private_active = repair(private)
    arms = {"fp8_layer": expected, "q4_0_layer": q4, "shared": corrected, "private": own,
            "pruned": q4.masked_fill(removed[..., None], 0), "mixed_equal": mixed}
    energy = float((expected * p[..., None]).square().sum())
    receipts = {name: float(((expected - pred) * p[..., None]).square().sum()) / energy
                for name, pred in arms.items()} if energy else {}
    coverage = {name: {"hits": int(mask.sum()), "probability": float(p[mask].sum()),
                       "distinct_tokens": int(mask.any(1).sum())}
                for name, mask in (("shared", shared_active), ("private", private_active), ("pruned", removed))}
    reduced = {name: (value * p[..., None]).sum(1) for name, value in arms.items()}
    return reduced, receipts, coverage


def through(target, layer, trace, output, tokens):
    start = perf_counter()
    owner = target.model.layers[layer].mlp
    original = owner.experts
    try:
        if output is not None:
            owner.experts = ReplayRouted(trace, output)
        with torch.inference_mode():
            _, hidden = target.hidden(tokens, use_cache=False)
            labels = torch.tensor(tokens[1:], dtype=torch.long, device=hidden.device)
            nll = float(F.cross_entropy(target.head(hidden[:-1]).float(), labels, reduction="sum"))
    finally:
        owner.experts = original
    return {"tokens": len(tokens) - 1, "nll_sum": nll, "elapsed_s": perf_counter() - start}


def score_case(target, model_dir, layer, tokens, ordinal, cache, shared, private, pruned):
    from mosaic19.model19 import BASE, Store, dequant
    frozen = tensor_binding(target.model)
    trace = capture(target, [tokens], (layer,))[layer][0]
    x, ids, p = [value.cpu() for value in trace]
    saved = {name: torch.zeros((*ids.shape, x.shape[-1]), dtype=torch.float32)
             for name in ("teacher", "q4_0", "mixed_equal")}
    _, unpack4 = codec("Q4_0")
    _, unpack5 = codec("Q5_0")
    with Store(model_dir) as store:
        for eid in ids.unique().tolist():
            token, slot = torch.where(ids == eid)
            active = x[token].to(target.device)
            by_arm = {name: [] for name in saved}
            for role in ROLES:
                q4, q5, shape, promoted = cache[(eid, role)]
                decoded = unpack4(q4)
                alt = np.concatenate((unpack5(q5), decoded[promoted:])) if promoted else decoded
                key = f"{BASE}layers.{layer}.mlp.experts.{eid}.{role}_proj.weight"
                original = dequant(store.get(key), store.get(key + "_scale_inv")).float()
                by_arm["teacher"].append(original.to(target.device))
                by_arm["q4_0"].append(torch.from_numpy(decoded.reshape(shape)).to(target.device))
                by_arm["mixed_equal"].append(torch.from_numpy(alt.reshape(shape)).to(target.device))
            for name, weights in by_arm.items():
                saved[name][token, slot] = expert(active, weights).cpu()

    study = Study([trace], x, ids, p, saved, {})
    mixture, nmse, coverage = mix_arms(target, study, 0, len(tokens), shared, private, pruned)
    order = ["dp6", "fp8_layer", "q4_0_layer", "shared", "private", "pruned", "mixed_equal"]
    rotate = ordinal % len(order)
    case_order = order[rotate:] + order[:rotate]
    if ordinal % 2:
        case_order = case_order[::-1]
    scores = {name: through(target, layer, trace, mixture.get(name), tokens) for name in case_order}
    if frozen != tensor_binding(target.model):
        raise RuntimeError("Frozen weights changed")
    return {"layer": layer, "ordinal": ordinal + 1, "nmse": nmse, "routing_coverage": coverage,
            "arm_order": case_order, "activation_sha256": [content_sha(t) for t in trace],
            "scores": scores, "frozen_tensor_count": len(frozen)}

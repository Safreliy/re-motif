"""Causal Q4_0 on selected real experts, with paired in-network intervention."""
from contextlib import ExitStack, contextmanager
import hashlib
import numpy as np
from time import perf_counter
import torch
from torch import nn
from torch.nn import functional as F
from .codec import check_known_block, check_q5_0_block, codec


def read_weights(store, layer, experts, device, additional_bytes):
    from mosaic19.model19 import BASE, dequant
    pack, unpack = codec("Q4_0")
    pack5, unpack5 = codec("Q5_0")
    if additional_bytes % 4:
        raise ValueError("Equal-byte allocation must be a whole number of Q5_0 blocks")
    promote = additional_bytes // 4
    models = {}
    total_blocks = len(experts) * 3 * (2048 * 512 // 32)
    consumed = 0
    for expert in experts:
        teacher, base, equal, receipts = [], [], [], []
        for role in ("gate", "up", "down"):
            name = f"{BASE}layers.{layer}.mlp.experts.{expert}.{role}_proj.weight"
            weight = dequant(store.get(name), store.get(name + "_scale_inv"))
            blocks = weight.float().numpy().reshape(-1, 32)
            encoded = pack(blocks)
            decoded = unpack(encoded)
            stop = consumed + len(blocks)
            first = (promote * stop // total_blocks) - (promote * consumed // total_blocks)
            consumed = stop
            promoted = pack5(blocks[:first])
            alt = np.concatenate((unpack5(promoted), decoded[first:]))
            teacher.append(weight.to(device=device, dtype=torch.float32))
            base.append(torch.from_numpy(decoded.reshape(tuple(weight.shape))).to(device=device))
            equal.append(torch.from_numpy(alt.reshape(tuple(weight.shape))).to(device=device))
            receipts.append({"role": role, "shape": list(weight.shape), "qtype": "Q4_0",
                             "codec_bytes": encoded.nbytes, "equal_q5_0_blocks": first,
                             "equal_codec_bytes": promoted.nbytes + encoded[first:].nbytes,
                             "sha256_q4_0": hashlib.sha256(encoded.tobytes()).hexdigest(),
                             "sha256_equal": hashlib.sha256(promoted.tobytes() + encoded[first:].tobytes()).hexdigest()})
        models[expert] = teacher, base, equal, receipts
    if consumed != total_blocks:
        raise ValueError("Unexpected expert matrix dimensions")
    delta = sum(r["equal_codec_bytes"] - r["codec_bytes"] for model in models.values() for r in model[3])
    if delta != additional_bytes:
        raise RuntimeError("Equal-byte control did not match exactly")
    return models


def expert(x, weights):
    gate, up, down = weights
    x = x.float()
    return F.linear(F.silu(F.linear(x, gate)) * F.linear(x, up), down)


def capture(target, prompts, layers):
    rows = {layer: [] for layer in layers}

    def hook(layer):
        def remember(module, args):
            rows[layer].append(tuple(t.detach().clone() for t in args))
        return remember

    with torch.no_grad(), ExitStack() as stack:
        for i in layers:
            handle = target.model.layers[i].mlp.experts.register_forward_pre_hook(hook(i))
            stack.callback(handle.remove)
        for tokens in prompts:
            target.hidden(tokens, use_cache=False)
    return rows


def route_samples(rows, models, mode="base"):
    data = {}
    for expert_id, (teacher, base, equal, _) in models.items():
        subset_x, subset_p = [], []
        for x, ids, p in rows:
            token, slot = torch.where(ids == expert_id)
            subset_x.append(x[token].float())
            subset_p.append(p[token, slot].float().unsqueeze(1))
        x = torch.cat(subset_x)
        p = torch.cat(subset_p)
        with torch.no_grad():
            y, q = expert(x, teacher), expert(x, equal if mode == "equal" else base)
        data[expert_id] = (x, p, y, q)
    return data


class Repair(nn.Module):
    """Same 30 SwiGLU blocks and eight edge slots per expert in each arm."""
    def __init__(self, experts, hidden, device, shared):
        super().__init__()
        if len(experts) != 4:
            raise ValueError("Four expert positions required for the matched pilot")
        self.experts = dict(zip(experts, range(len(experts)), strict=True))
        self.gate = nn.Parameter(torch.randn(30, hidden, device=device) * 0.02)
        self.up = nn.Parameter(torch.randn(30, hidden, device=device) * 0.02)
        self.down = nn.Parameter(torch.zeros(30, hidden, device=device))
        self.coef = nn.Parameter(torch.ones(4, 8, device=device))
        if shared:
            slots = [list(range(start, start + 8)) for start in (0, 7, 15, 22)]
        else:
            slots = [list(range(0, 8)), list(range(8, 16)), list(range(16, 23)) + [16],
                     list(range(23, 30)) + [23]]
        mask = torch.ones(4, 8, device=device)
        if not shared:
            mask[2:, -1] = 0
        self.register_buffer("slots", torch.tensor(slots, dtype=torch.int16, device=device))
        self.register_buffer("mask", mask.to(torch.uint8))

    def forward(self, x, expert_id):
        row = self.experts[expert_id]
        select = self.slots[row].long()
        z = F.silu(F.linear(x.float(), self.gate[select])) * F.linear(x.float(), self.up[select])
        return (z * self.coef[row] * self.mask[row]) @ self.down[select]

    def footprint(self):
        return sum(t.nbytes for t in self.state_dict().values())


def loss(data, repair=None, pruned=()):
    error = None
    scale = None
    for expert_id, (x, p, actual, base) in data.items():
        if expert_id in pruned:
            residual = actual
        else:
            pred = base if repair is None else base + repair(x, expert_id)
            residual = actual - pred
        err = (p * residual).square().sum()
        norm = (p * actual).square().sum()
        error = err if error is None else error + err
        scale = norm if scale is None else scale + norm
    return error / scale.clamp_min(1e-12)


def train_repair(train, dev, shared, seed, steps=(16, 32, 64)):
    torch.manual_seed(seed)
    x = next(iter(train.values()))[0]
    repair = Repair(train, x.shape[-1], x.device, shared)
    optimizer = torch.optim.AdamW(repair.parameters(), lr=3e-4)
    best_score, best, chosen_step = float("inf"), None, None
    for step in range(1, steps[-1] + 1):
        optimizer.zero_grad(set_to_none=True)
        loss(train, repair).backward()
        optimizer.step()
        if step in steps:
            with torch.no_grad():
                score = float(loss(dev, repair))
            if score < best_score:
                best_score, chosen_step = score, step
                best = {k: v.detach().clone() for k, v in repair.state_dict().items()}
    if best is None:
        raise RuntimeError("No valid repair checkpoint")
    repair.load_state_dict(best)
    return repair.eval().requires_grad_(False), chosen_step


class Intervention(nn.Module):
    def __init__(self, original, models, mode, repair=None, pruned=()):
        super().__init__()
        self.original = original
        self.models = models
        self.mode = mode
        self.repair = repair
        self.pruned = set(pruned)
        self.coverage = []

    def forward(self, x, ids, p):
        keep = torch.ones_like(ids, dtype=torch.bool)
        for expert_id in self.models:
            keep &= ids != expert_id
        hits = torch.stack([(ids == expert_id).sum() for expert_id in self.models])
        self.coverage.append((hits, ids.numel(), (p.float() * ~keep).sum(), p.float().sum()))
        existing = self.original(x, ids, p * keep).float()
        for expert_id, (teacher, base, equal, _) in self.models.items():
            if expert_id in self.pruned:
                continue
            token, slot = torch.where(ids == expert_id)
            basis = {"teacher": teacher, "q4_0": base, "equal": equal}[self.mode]
            vec = expert(x[token], basis)
            if self.repair is not None:
                vec = vec + self.repair(x[token], expert_id)
            existing.index_add_(0, token, vec * p[token, slot].float().unsqueeze(1))
        return existing.to(x.dtype)


@contextmanager
def substitute(target, layers, mode, repairs, pruned):
    saved = {}
    installed = {}
    try:
        for index, weights in layers.items():
            owner = target.model.layers[index].mlp
            saved[index] = owner.experts
            owner.experts = Intervention(owner.experts, weights, mode, repairs.get(index), pruned.get(index, ()))
            installed[index] = owner.experts
        yield installed
    finally:
        for index, original in saved.items():
            target.model.layers[index].mlp.experts = original


def score(target, prompts):
    with torch.inference_mode():
        cases = []
        for ids in prompts:
            start = perf_counter()
            _, hidden = target.hidden(ids, use_cache=False)
            logits = target.head(hidden[:-1]).float()
            labels = torch.tensor(ids[1:], dtype=torch.long, device=logits.device)
            nll = float(F.cross_entropy(logits, labels, reduction="sum"))
            cases.append({"tokens": len(labels), "nll_sum": nll, "elapsed_s": perf_counter() - start})
        return cases


def tensor_binding(model):
    return {name: (t.data_ptr(), t._version, tuple(t.shape))
            for name, t in [*model.named_parameters(), *model.named_buffers()]}


def pilot(target, model_dir, train, dev, evaluation, layer_ids=(0, 20, 39)):
    from mosaic19.model19 import Store
    fixture = {"Q4_0": check_known_block(), "Q5_0": check_q5_0_block()}
    unchanged = tensor_binding(target.model)
    start = perf_counter()
    snapshots = capture(target, train, layer_ids)
    validation = capture(target, dev, layer_ids)
    evaluation_routes = capture(target, evaluation, layer_ids)
    basis, shared, private, pruned = {}, {}, {}, {}
    observations = []
    with Store(model_dir) as store:
        for i in layer_ids:
            routes = torch.cat([ids.flatten() for _, ids, _ in snapshots[i]])
            counts = torch.bincount(routes, minlength=256).tolist()
            picked = sorted(range(256), key=lambda e: (-counts[e], e))[:4]
            size = Repair(picked, snapshots[i][0][0].shape[-1], target.device, True).footprint()
            basis[i] = read_weights(store, i, picked, target.device, size)
            train_rows, dev_rows = (route_samples(rows[i], basis[i]) for rows in (snapshots, validation))
            if any(not len(entry[0]) for entry in train_rows.values()) or not any(len(entry[0]) for entry in dev_rows.values()):
                raise RuntimeError("Insufficient independent routed activations")
            shared[i], shared_step = train_repair(train_rows, dev_rows, True, 2201)
            private[i], private_step = train_repair(train_rows, dev_rows, False, 2201)
            pruned[i] = [picked[-1]]
            with torch.no_grad():
                eval_rows = route_samples(evaluation_routes[i], basis[i])
                covered = any(len(row[0]) for row in eval_rows.values())
                eval_loss = {
                    "q4_0": float(loss(eval_rows)),
                    "shared": float(loss(eval_rows, shared[i])),
                    "private": float(loss(eval_rows, private[i])),
                    "q4_0_pruned": float(loss(eval_rows, pruned=pruned[i])),
                    "equal_bytes": float(loss(route_samples(evaluation_routes[i], basis[i], "equal"))),
                } if covered else None
                base_loss = float(loss(dev_rows))
                shared_loss = float(loss(dev_rows, shared[i]))
                private_loss = float(loss(dev_rows, private[i]))
                observations.append({
                    "layer": i, "experts": picked, "designed_pruning": pruned[i],
                    "train_routed": [len(train_rows[e][0]) for e in picked],
                    "dev_routed": [len(dev_rows[e][0]) for e in picked],
                    "eval_routed": [len(eval_rows[e][0]) for e in picked],
                    "eval_weighted_nmse": eval_loss,
                    "eval_shared_recovered_fraction": (eval_loss["q4_0"] - eval_loss["shared"]) / eval_loss["q4_0"]
                    if eval_loss and eval_loss["q4_0"] else None,
                    "eval_private_recovered_fraction": (eval_loss["q4_0"] - eval_loss["private"]) / eval_loss["q4_0"]
                    if eval_loss and eval_loss["q4_0"] else None,
                    "bank_active_edge_slots": {"shared": 32, "private": 30},
                    "dev_weighted_nmse": {"q4_0": base_loss, "shared": shared_loss, "private": private_loss,
                                      "q4_0_pruned": float(loss(dev_rows, pruned=pruned[i])),
                                      "equal_bytes": float(loss(route_samples(validation[i], basis[i], "equal")))},
                    "shared_recovered_fraction": (base_loss - shared_loss) / base_loss if base_loss else None,
                    "private_recovered_fraction": (base_loss - private_loss) / base_loss if base_loss else None,
                    "selected_steps": {"shared": shared_step, "private": private_step},
                    "repair_bytes": {"shared": shared[i].footprint(), "private": private[i].footprint()},
                    "repair_mac_per_active_expert": 8 * 3 * next(iter(train_rows.values()))[0].shape[-1],
                    "weights": {e: basis[i][e][3] for e in picked},
                })
    fit_s = perf_counter() - start
    network = {"dp6_network": score(target, evaluation)}
    arms = (("fp8_selected", "teacher", {}, {}), ("q4_0_selected", "q4_0", {}, {}),
            ("q4_0_shared", "q4_0", shared, {}), ("q4_0_private", "q4_0", private, {}),
            ("q4_0_pruning_control", "q4_0", {}, pruned), ("mixed_q4_q5_equal_bytes", "equal", {}, {}))
    coverage = {}
    for name, mode, repairs, excluded in arms:
        with substitute(target, basis, mode, repairs, excluded) as installed:
            network[name] = score(target, evaluation)
            coverage[name] = {
                i: [{"selected_expert_hits": hit.tolist(), "total_routes": count,
                     "selected_probability_sum": float(p), "total_probability_sum": float(total)}
                    for hit, count, p, total in branch.coverage]
                for i, branch in installed.items()
            }
        if tensor_binding(target.model) != unchanged:
            raise RuntimeError("Frozen in-network tensor identity or version changed")
    return {"scope": "four routed experts per selected layer; Q4_0 decoded weights with Torch FP32 compute",
            "codec_fixture_hex": fixture, "local": observations, "network": network,
            "network_route_coverage": coverage, "restored_frozen_tensor_count": len(unchanged),
            "metadata": {"descriptors": "same 12 tensor descriptors per layer across all modes",
                         "repair_slots_coefficient_mask_in_payload": True,
                         "mixed_block_partition": "implicit deterministic ranges, no explicit per-block indices",
                         "whole_file_container_bytes": None},
            "capture_load_and_fit_s": fit_s}

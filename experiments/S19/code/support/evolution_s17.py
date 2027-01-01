"""Activation-matched merges, exact splits and residual-based growth for S17."""
from collections import Counter
from dataclasses import dataclass
import math

import numpy as np
import torch

from model_s17 import (FF, GROUP, INVENTORY, LANES, LEVELS, PROJECTIONS, ROUTER_SHAPE, TILES,
                       VECTORS, WIDTH)


@dataclass(frozen=True)
class Match:
    source: int
    target: int
    activation_error: float


def count_owners(model):
    return torch.bincount(model.topology(), minlength=INVENTORY)


def route_counts(model):
    codes = model.hard_ids()
    counts = torch.zeros(ROUTER_SHAPE, dtype=torch.long)
    counts.scatter_add_(-1, codes, torch.ones_like(codes))
    return counts.flatten()


def inventory(model):
    owners = count_owners(model)
    consumers = torch.zeros_like(owners).scatter_add_(0, model.topology(), route_counts(model))
    return {
        "capacity": INVENTORY, "free": int((owners == 0).sum()),
        "private": int((owners == 1).sum()), "shared": int((owners > 1).sum()),
        "shared_router_entries": int(owners[owners > 1].sum()),
        "shared_address_occurrences": int(consumers[owners > 1].sum()),
        "unreferenced_by_nibbles": int((consumers == 0).sum()),
    }


@torch.no_grad()
def activation_metric(model, inputs):
    """Mean local input pair covariance, weighted by the addressed group's scale squared."""
    grams = []
    counts = []
    callbacks = []

    def observe(index, _module, _args, output):
        pairs = output.reshape(-1, WIDTH // 2, 2).double()
        grams[index].add_(torch.einsum("npi,npj->pij", pairs, pairs))
        counts[index] += pairs.shape[0]

    for index, block in enumerate(model.blocks):
        grams.append(torch.zeros(WIDTH // 2, 2, 2, dtype=torch.float64))
        counts.append(0)
        callbacks.append(block.norm2.register_forward_hook(
            lambda module, args, output, i=index: observe(i, module, args, output)))
    try:
        for batch in inputs.split(8):
            model(batch)
    finally:
        for handle in callbacks:
            handle.remove()
    metrics = []
    for index, projection in enumerate(model.projection_modules()):
        gram = (grams[index // 2] / counts[index // 2]).repeat(VECTORS // (WIDTH // 2), 1, 1)
        scale_sq = projection.scale().double().square().repeat_interleave(GROUP // 2).reshape(TILES, VECTORS)
        contributions = (scale_sq[..., None, None] * gram).unsqueeze(1).expand(TILES, LANES, VECTORS, 2, 2)
        metric = gram.new_zeros(TILES, LANES, LEVELS, 2, 2)
        metric.scatter_add_(2, projection.ids[..., None, None].expand_as(contributions), contributions)
        metrics.append(metric)
    return torch.stack(metrics).reshape(INVENTORY, 2, 2)


def quadratic(vector, covariance):
    return (vector[..., None, :] @ covariance @ vector[..., :, None]).squeeze(-1).squeeze(-1).clamp_min(0)


@torch.no_grad()
def candidates(model, metric, max_error):
    topology = model.topology()
    owners = count_owners(model)[topology]
    book = model.bank[topology].half().double()
    occurrences = route_counts(model)
    grid = torch.arange(INVENTORY).reshape(PROJECTIONS, -1)
    src, dst = [], []
    for i in range(PROJECTIONS):
        for j in range(PROJECTIONS):
            if i != j:
                src.append(grid[i])
                dst.append(grid[j])
    from_route, to_route = torch.cat(src), torch.cat(dst)
    private = (owners[from_route] == 1) & (owners[to_route] == 1)
    in_use = (occurrences[from_route] > 0) & (occurrences[to_route] > 0)
    delta = book[to_route] - book[from_route]
    error = (quadratic(delta, metric[from_route]) /
             quadratic(book[from_route], metric[from_route]).clamp_min(1e-12)).sqrt()
    acceptable = (error <= max_error) & private & in_use
    matches = [Match(s, t, e) for s, t, e in zip(from_route[acceptable].tolist(),
                                                to_route[acceptable].tolist(),
                                                error[acceptable].tolist(), strict=True)]
    return matches, {"proposed": len(from_route), "nonprivate": int((~private).sum()),
                     "inactive": int((private & ~in_use).sum()),
                     "activation_error": int((private & in_use & ~acceptable).sum())}


class Evolution:
    def __init__(self, model, optimizer, settings, seed):
        self.model = model
        self.optimizer = optimizer
        self.settings = settings
        self.seed = seed
        self.nursery = []

    def snapshot(self):
        state = self.optimizer.state[self.model.bank]
        return (self.model.bank.detach().clone(), self.model.router.clone(),
                {key: value.clone() for key, value in state.items()}, self.nursery.copy())

    @torch.no_grad()
    def restore(self, snapshot):
        bank, router, state, nursery = snapshot
        self.model.bank.copy_(bank)
        self.model.router.copy_(router)
        for key, value in state.items():
            self.optimizer.state[self.model.bank][key].copy_(value)
        self.nursery = nursery.copy()

    @torch.no_grad()
    def allocate(self, vector):
        free = (count_owners(self.model) == 0).nonzero().flatten()
        if not len(free):
            raise RuntimeError("S17 capacity exhausted")
        index = int(free[0])
        evicted_nonzero = bool(self.model.bank[index].count_nonzero())
        self.model.bank[index].copy_(vector)
        # Physical row reuse never touches the step or moments of other rows.
        state = self.optimizer.state[self.model.bank]
        for key in ("exp_avg", "exp_avg_sq"):
            state[key][index].zero_()
        return index, evicted_nonzero

    @torch.no_grad()
    def merge(self, metric, event_number):
        settings = self.settings
        matches, rejected = candidates(self.model, metric, settings["max_relative_activation_error"])
        topology = self.model.topology()
        consumers = route_counts(self.model)
        if self.model.mode == "random":
            # Local RNG and the same eligible pool, scan cost, quota and evaluation as live.
            rng = np.random.default_rng(np.random.SeedSequence([17, self.seed, event_number, 909]))
            ordered = [matches[i] for i in rng.permutation(len(matches))]
        else:
            ordered = sorted(matches, key=lambda match: (match.activation_error, match.source, match.target))
        claimed = set()
        applied = []
        for match in ordered:
            if match.source in claimed or match.target in claimed:
                rejected["overlap"] = rejected.get("overlap", 0) + 1
                continue
            if len(applied) >= settings["merge_quota"]:
                rejected["quota"] = rejected.get("quota", 0) + 1
                continue
            old, destination = int(topology[match.source]), int(topology[match.target])
            topology[match.source] = destination
            claimed.update((match.source, match.target))
            applied.append({"source_route": match.source, "target_route": match.target,
                            "released_physical": old, "destination_physical": destination,
                            "source_address_occurrences": int(consumers[match.source]),
                            "target_address_occurrences": int(consumers[match.target]),
                            "relative_activation_error": match.activation_error})
        return {"eligible": len(matches), "applied": applied, "rejected": rejected}

    def residuals(self):
        parts = self.model.projection_modules()
        ema = torch.stack([part.residual_ema for part in parts]).reshape(INVENTORY, 2)
        magnitude = torch.stack([part.residual_size_ema for part in parts]).flatten()
        consistency = (ema.norm(dim=-1) / magnitude.clamp_min(1e-12)).clamp_max(1)
        return ema, consistency

    @torch.no_grad()
    def split(self):
        topology = self.model.topology()
        owners = count_owners(self.model)[topology]
        occurrences = route_counts(self.model)
        residual, consistency = self.residuals()
        eligible = ((owners > 1) & (occurrences > 0)).nonzero().flatten().tolist()
        ranking = residual.norm(dim=-1) * consistency
        ordered = sorted(eligible, key=lambda route: (-float(ranking[route]), route))
        before = self.model.bank[topology].half()
        applied = []
        rejected = Counter()
        for route in ordered:
            old = int(topology[route])
            if len(applied) >= self.settings["split_quota"]:
                rejected["quota"] += 1
                continue
            if int((topology == old).sum()) <= 1:
                rejected["last_consumer"] += 1
                continue
            new, evicted = self.allocate(self.model.bank[old])
            topology[route] = new
            self.nursery.append(route)
            applied.append({"split_route": route, "source_physical": old, "new_physical": new,
                            "reused_unreferenced_value": evicted, "address_occurrences": int(occurrences[route]),
                            "residual_consistency": float(consistency[route])})
        if not torch.equal(self.model.bank[topology].half(), before):
            raise ValueError("Split changed an effective FP16 book vector")
        return {"eligible": len(eligible), "applied": applied, "rejected": dict(rejected), "exact_copy": True}

    @torch.no_grad()
    def grow(self, metric):
        topology = self.model.topology()
        occurrences = route_counts(self.model)
        residual, consistency = self.residuals()
        applied = []
        rejected = Counter()
        eligible = 0
        for route in self.nursery:
            old = int(topology[route])
            if not int(occurrences[route]):
                rejected["inactive"] += 1
                continue
            if float(consistency[route]) < self.settings["min_residual_consistency"]:
                rejected["inconsistent"] += 1
                continue
            vector = self.model.bank[old].half().float()
            direction = residual[route] / residual[route].norm().clamp_min(1e-12)
            novel = (vector + direction * vector.norm().clamp_min(0.1) * self.settings["grow_relative_step"])
            novel = novel.half().float()
            if torch.equal(vector, novel):
                rejected["fp16_no_change"] += 1
                continue
            error = math.sqrt(float(quadratic((novel - vector).double(), metric[route])
                                    / quadratic(vector.double(), metric[route]).clamp_min(1e-12)))
            if error > self.settings["max_relative_activation_error"]:
                rejected["activation_error"] += 1
                continue
            eligible += 1
            new, evicted = self.allocate(novel)
            topology[route] = new
            applied.append({"grown_route": route, "released_physical": old, "new_physical": new,
                            "reused_unreferenced_value": evicted, "address_occurrences": int(occurrences[route]),
                            "relative_activation_error": error, "residual_consistency": float(consistency[route]),
                            "fp16_delta_norm": float((novel - vector).norm())})
        return {"eligible": eligible, "applied": applied, "rejected": dict(rejected)}

    def verify_unchanged_optimizer_rows(self, snapshot, applied):
        changed = {item["new_physical"] for item in applied if "new_physical" in item}
        untouched = torch.ones(INVENTORY, dtype=torch.bool)
        untouched[list(changed)] = False
        state = self.optimizer.state[self.model.bank]
        for key, before in snapshot[2].items():
            old = before[untouched] if before.ndim == 2 else before
            current = state[key][untouched] if before.ndim == 2 else state[key]
            if not torch.equal(current, old):
                raise ValueError("A structural event changed an untouched AdamW state")
        return int(untouched.sum())

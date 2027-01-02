"""Train Stage B from physical A donors using only the open panel."""

from argparse import ArgumentParser
from copy import deepcopy
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
from time import monotonic

import torch
from torch import nn
import torch.nn.functional as F

from a_base import BASE_BYTES, SHAPE, configure_runtime, q11, restore, rss_bytes, sha, tensor_sha
from b_data import BATCH, CFG, DOMAINS, PROTOCOL, bpb, score_pool, support
from b_patch import (FULL_HEADER, HEADER, KINDS, PAYLOAD_BYTES, factor_specs, fp16, invariants, load_model,
                     pack_indices, pack_patch, probe, safe_path, tuned_weights, write_atomic)


class Addresses(nn.Module):
    def __init__(self, base, method):
        super().__init__()
        self.base = base
        self.indices = base.indices.clone()
        self.tiles = torch.arange(len(self.indices))[:, None]
        self.mapped = base.book @ base.maps[:, None]
        variation = self.mapped - self.mapped.mean(-2, keepdim=True)
        self.spread = variation.square().mean((1, 2, 3), keepdim=False).sqrt().clamp_min(1e-8)[:, None, None]
        if method == "ste":
            zone = torch.zeros((*self.indices.shape, self.mapped.size(-2)))
            zone.scatter_(-1, self.indices.long().unsqueeze(-1), CFG["plain_ste"]["initial_winner_logit"])
            self.logits = nn.Parameter(zone)
        else:
            self.offset = nn.Parameter(torch.zeros_like(base.weights.view(len(self.indices), -1, 2)))
        self.method = method
        self.step_changes = 0

    def hard_weights(self):
        return q11.unpack("private", SHAPE, (self.indices, self.base.book, self.base.maps, torch.empty(0)))

    def forward(self, x):
        hard = self.hard_weights()
        if self.method == "ste":
            soft = (self.logits / CFG["plain_ste"]["temperature"]).softmax(-1)
            zero = soft - soft.detach()
            vec = zero @ self.mapped
            surrogate = vec.sum(1)
        else:
            surrogate = (self.offset - self.offset.detach()) * self.spread
        return self.base.net(x, hard + surrogate.view_as(hard))

    @torch.no_grad()
    def after_step(self):
        old = self.indices
        if self.method == "ste":
            self.indices = self.logits.argmax(-1).to(old.dtype)
        else:
            cfg = CFG["projected_addresses"]
            old_values = self.hard_weights().view(len(old), -1, 2)
            target = old_values + self.offset * self.spread
            self.indices = old.clone()
            for _ in range(cfg["sweeps_per_step"]):
                for bank in range(2):
                    book = self.mapped[:, bank]
                    current = book[self.tiles, self.indices[:, bank].long()]
                    other = self.mapped[:, 1 - bank][self.tiles, self.indices[:, 1 - bank].long()]
                    residual_target = target - other
                    distances = book.square().sum(-1)[:, None] - 2 * (residual_target @ book.transpose(1, 2))
                    next_id = distances.argmin(-1)
                    move = book[self.tiles, next_id] - current
                    size = move.square().sum(-1)
                    gain = 2 * ((residual_target - current) * move).sum(-1) - size
                    take = gain > cfg["hysteresis"] * size
                    self.indices[:, bank] = torch.where(take, next_id, self.indices[:, bank])
            new_values = self.hard_weights().view_as(old_values)
            self.offset.copy_(((target - new_values) / self.spread).clamp(
                -cfg["residual_clip_tile_spread"], cfg["residual_clip_tile_spread"]))
        self.step_changes += int((old != self.indices).sum())

    def export(self, base_sha):
        return pack_patch(self.method, base_sha, pack_indices(self.indices)), self.hard_weights(), {}


class Factors(nn.Module):
    def __init__(self, base, method, seed):
        super().__init__()
        self.base = base
        self.method = method
        self.specs = factor_specs(KINDS[method])
        rng = torch.Generator().manual_seed(seed + 20112000)
        self.left, self.right = nn.ParameterList(), nn.ParameterList()
        for spec in self.specs:
            lhs, rhs = spec.shapes
            self.left.append(nn.Parameter(torch.zeros(lhs)))
            self.right.append(nn.Parameter(torch.empty(rhs).uniform_(-1 / math.sqrt(spec.in_size),
                                                                       1 / math.sqrt(spec.in_size),
                                                                       generator=rng)))

    def effective(self):
        def paid(t):
            return t.detach().half().float() + (t - t.detach())

        values = [(paid(left), paid(right)) for left, right in zip(self.left, self.right, strict=True)]
        return tuned_weights(self.base, self.specs, values)

    def forward(self, x):
        weights, dense = self.effective()
        if dense:
            return torch.func.functional_call(self.base.net, dense, (x, weights))
        return self.base.net(x, weights)

    def export(self, base_sha):
        payload = b"".join(fp16(t) for pair in zip(self.left, self.right, strict=True) for t in pair)
        weights, dense = self.effective()
        return pack_patch(self.method, base_sha, payload), weights, dense


class Full(nn.Module):
    kind, shape = "dense", SHAPE

    def __init__(self, base):
        super().__init__()
        self.net = deepcopy(base.net).requires_grad_(True)
        self.w = nn.Parameter(base.weights.clone())
        self.vocab = base.vocab

    def forward(self, x=None, *, export=False):
        return self.w.half().float() if export else self.net(x, self.w)

    def export(self, base_sha):
        raw, _, weights = q11.export(self.net, self, self.vocab)
        return FULL_HEADER + raw[3:], weights, {}


def opt_receipt(optimizer, model):
    size, buffers, steps = 0, 0, set()
    for state in optimizer.state.values():
        steps.add(int(state["step"]))
        for val in state.values():
            if isinstance(val, torch.Tensor):
                size += val.numel() * val.element_size()
                buffers += 1
    return dict(state_tensor_bytes=size, state_tensors=buffers, unique_steps=sorted(steps),
                parameter_tensors=len(tuple(model.parameters())),
                trainable_elements=sum(p.numel() for p in model.parameters()),
                parameter_bytes=sum(p.numel() * p.element_size() for p in model.parameters()),
                state_sha256=tensor_sha([value for step in optimizer.state.values() for value in step.values()
                                         if isinstance(value, torch.Tensor)]))


def schedule(progress):
    cfg = CFG["optimizer"]
    warmup, floor = cfg["warmup_fraction"], cfg["cosine_floor_factor"]
    return max(progress / warmup, 0.01) if progress < warmup else (
        floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * min((progress - warmup) / (1 - warmup), 1))))


def guard(scratch):
    if datetime.now(timezone.utc) >= datetime.fromisoformat(CFG["historical_main_cutoff"]):
        raise RuntimeError("S20 historical main compute cutoff has passed")
    if rss_bytes() > CFG["limits"]["rss_bytes"]:
        raise RuntimeError("S20 RSS budget exceeded")
    if sum(p.stat().st_size for p in scratch.rglob("*") if p.is_file()) > CFG["limits"]["scratch_bytes"]:
        raise RuntimeError("S20 scratch budget exceeded")


def base_fields(donor):
    return {key: donor[key] for key in ("scratch_relative_path", "file_sha256", "file_bytes",
                                        "non_address_sha256", "decoded_ffn_sha256")}


def fit_one(scratch, donor, stream, domain, seed, method, lr, steps, output,
            *, cohort="grid", cap_seconds=None, measure_dev=False, batch_prep_s=0.0,
            donor_arm=None):
    guard(scratch)
    started = monotonic()
    base = restore(safe_path(scratch, donor["scratch_relative_path"]), donor["file_sha256"])
    restored_at = monotonic()
    if base.non_address_sha256 != donor["non_address_sha256"]:
        raise ValueError("Unexpected donor frozen tensors")
    if base.weights.requires_grad or any(p.requires_grad for p in base.net.parameters()):
        raise ValueError("Base must be frozen")
    if method in ("address", "ste"):
        model = Addresses(base, method)
    elif method in ("lowrank", "wider"):
        model = Factors(base, method, seed)
    else:
        if method != "full":
            raise ValueError("Unknown adaptation method")
        model = Full(base)
    with torch.no_grad():
        x = probe()
        if not torch.equal(base.net(x, base.weights), model(x)):
            raise ValueError("Adaptation changed initial logits")
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, betas=tuple(CFG["optimizer"]["betas"]),
                                  eps=CFG["optimizer"]["epsilon"], weight_decay=CFG["optimizer"]["weight_decay"])
    initialized = monotonic()
    actual = 0
    recent_step_times = []
    losses = []
    for step in range(steps):
        now = monotonic()
        progress = (step + 1) / steps
        if cap_seconds is not None:
            train_deadline = started + cap_seconds - CFG["secondary"]["timed_finalization_reserve_seconds"]
            if now + max(recent_step_times[-8:], default=0.0) >= train_deadline:
                break
            progress = (now - started) / (train_deadline - started)
        optimizer.param_groups[0]["lr"] = lr * schedule(progress)
        batch = stream.batch(step)
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(batch[:, :-1]).flatten(0, 1), batch[:, 1:].reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), CFG["optimizer"]["clip_global_norm"],
                                       error_if_nonfinite=True)
        optimizer.step()
        if isinstance(model, Addresses):
            model.after_step()
        losses.append(float(loss.detach()))
        actual += 1
        recent_step_times.append(monotonic() - now)
        if actual % 64 == 0:
            guard(scratch)
    trained = monotonic()
    if not actual:
        raise ValueError("No adaptation update completed")
    optimizer_state = opt_receipt(optimizer, model)
    with torch.no_grad():
        raw, online, online_dense = model.export(donor["file_sha256"])
    write_atomic(output, raw)
    method_is_full = method == "full"
    patch = dict(scratch_relative_path=str(output.relative_to(scratch)), file_bytes=len(raw),
                 metadata_bytes=3 if method_is_full else HEADER.size, file_sha256=sha(raw),
                 payload_bytes=len(raw) - (3 if method_is_full else HEADER.size),
                 incremental_deployment_bytes=None if method_is_full else len(raw),
                 deployment_bytes=len(raw) if method_is_full else BASE_BYTES + len(raw),
                 source_plus_export_bytes=BASE_BYTES + len(raw))
    if not method_is_full and (patch["payload_bytes"] != PAYLOAD_BYTES or
                               patch["file_bytes"] != CFG["patch"]["append_bytes"]):
        raise ValueError("Byte mismatch in one of the paid formats")
    arm = donor_arm or donor["arm"]
    rec = dict(id=f"{cohort}/{domain}/{seed}/{arm}/{method}", cohort=cohort, support_domain=domain,
               seed=seed, donor_arm=arm, method=method, base=base_fields(donor), patch=patch,
               peak_lr=lr, support=stream.ledger(actual),
               optimizer=optimizer_state, final_train_nll=losses[-1],
               mean_last_16_train_nll=math.fsum(losses[-16:]) / len(losses[-16:]))
    decoded = load_model(scratch, rec)
    if not torch.equal(online, decoded.weights) or any(not torch.equal(value, decoded.dense[key])
                                                      for key, value in online_dense.items()):
        raise ValueError("The independently loaded patch changed exported weight values")
    checks = invariants(scratch, rec, decoded)
    if checks["changed_probe_logits"] == 0:
        raise ValueError("Patch has no effect on the probe")
    if isinstance(model, Addresses):
        changed = checks["changed_addresses"]
        rec["addresses"] = dict(total=model.indices.numel(), changed=changed,
                                churn=changed / model.indices.numel(),
                                total_step_switches=model.step_changes,
                                dictionary_codes_used=int(F.one_hot(model.indices.long(), 16).any(2).sum()),
                                dictionary_codes_possible=int(model.indices.shape[0] * 2 * 16))
        if not changed:
            raise ValueError("Address patch has no changed hard addresses")
    order_raw = stream.order_rows[:actual * BATCH].tobytes()
    order_path = output.parent / f"positions-{rec['support']['order_sha256']}.u32"
    if not order_path.exists():
        write_atomic(order_path, order_raw)
    if sha(order_path.read_bytes()) != rec["support"]["order_sha256"]:
        raise ValueError("Position-order archive differs from the matched support")
    rec["support"]["order_scratch_relative_path"] = str(order_path.relative_to(scratch))
    completed = monotonic()
    rec["checks"] = checks
    rec["cost"] = dict(total_paid_s=completed - started, slot_base_restore_s=restored_at - started,
                       conversion_optimizer_setup_s=initialized - restored_at, train_s=trained - initialized,
                       export_restore_check_s=completed - trained, shared_batch_prep_s=batch_prep_s,
                       cap_seconds=cap_seconds, peak_process_rss_bytes=rss_bytes())
    if cap_seconds is not None and rec["cost"]["total_paid_s"] > cap_seconds:
        raise ValueError("Elapsed companion exceeded its paid cap")
    if measure_dev:
        start = monotonic()
        rows = score_pool(decoded.predict, stream.dev, [(key, group) for key, group, _ in stream.dev_rows])
        rec["dev"] = dict(bpb=bpb(rows), targets=sum(row["targets"] for row in rows), documents=len(rows))
        rec["cost"]["open_dev_eval_s"] = monotonic() - start
    guard(scratch)
    return rec


def save_json(path, value):
    write_atomic(Path(path), (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode())


def frozen_record(scratch, seed, arm, donor):
    start = monotonic()
    rec = dict(id=f"grid/frozen/{seed}/{arm}/frozen", cohort="grid", support_domain="frozen",
               seed=seed, donor_arm=arm, method="frozen", base=base_fields(donor), patch=None)
    model = load_model(scratch, rec)
    rec["checks"] = invariants(scratch, rec, model)
    rec["cost"] = dict(total_paid_s=monotonic() - start, peak_process_rss_bytes=rss_bytes())
    return rec


def train_grid(scratch, mode, publication):
    input_path = PROTOCOL.with_name("a_donors.json")
    donors = json.loads(input_path.read_bytes())["donors"]
    if {str(seed) for seed in CFG["seeds"]} != set(donors):
        raise ValueError("Donor seed roster differs from protocol")
    work = scratch / "s20-b"
    if mode == "smoke":
        seed = CFG["pilot"]["seed"]
        stream = support("pg_ops", seed)
        receipts = [fit_one(scratch, donors[str(seed)][arm], stream, "pg_ops", seed, method, lr, 24,
                            work / "smoke" / arm / f"{method}.s20b", cohort="smoke")
                    for arm in CFG["arms"]
                    for method, lr in (("address", 0.12), ("lowrank", 0.002), ("ste", 0.1),
                                       ("full", CFG["secondary"]["full_lr"]), ("wider", 0.002))]
        save_json(publication, {"models": receipts})
        return
    if mode == "pilot":
        seed = CFG["pilot"]["seed"]
        started = monotonic()
        grid = []
        selection = {}
        for domain in DOMAINS:
            prep = monotonic()
            stream = support(domain, seed)
            prep = monotonic() - prep
            selection[domain] = {}
            for method in CFG["methods"]:
                candidates = []
                for idx, lr in enumerate(CFG["pilot"]["learning_rates"][method]):
                    pair = [fit_one(scratch, donors[str(seed)][arm], stream, domain, seed, method, lr,
                                    CFG["pilot"]["steps"],
                                    work / "pilot" / domain / f"{method}-{idx}" / f"{arm}.s20b",
                                    cohort=f"pilot-{idx}", measure_dev=True, batch_prep_s=prep)
                            for arm in CFG["arms"]]
                    grid.extend(pair)
                    candidates.append((math.fsum(r["dev"]["bpb"] for r in pair) / len(pair), lr))
                selection[domain][method] = min(candidates)[1]
                print(json.dumps({"pilot_domain": domain, "method": method, "candidates_mean_bpb": candidates,
                                  "selected_lr": selection[domain][method]}), flush=True)
            save_json(publication, dict(models=grid, selection=selection, wall_s=monotonic() - started))
        return
    first_pass = PROTOCOL.with_name("b_pilot.json")
    pilot = json.loads(first_pass.read_bytes())
    if len(pilot["models"]) != len(DOMAINS) * len(CFG["methods"]) * 6:
        raise ValueError("All initial paired open pilot fits are required")
    if mode == "pilot-extend":
        started = monotonic()
        grid = []
        first_selection = pilot["selection"]
        selection = deepcopy(first_selection)
        seed = CFG["pilot"]["seed"]
        for domain in DOMAINS:
            prep = monotonic()
            stream = support(domain, seed)
            prep = monotonic() - prep
            for method in CFG["methods"]:
                winner = first_selection[domain][method]
                prior = CFG["pilot"]["learning_rates"][method]
                if winner not in (prior[0], prior[-1]):
                    continue
                neighbor = CFG["pilot"]["one_boundary_extension"]["rates"][method][int(winner == prior[-1])]
                pair = [fit_one(scratch, donors[str(seed)][arm], stream, domain, seed, method, neighbor,
                                CFG["pilot"]["steps"], work / "pilot-extension" / domain / method / f"{arm}.s20b",
                                cohort="pilot-extension", measure_dev=True, batch_prep_s=prep)
                        for arm in CFG["arms"]]
                old = [r["dev"]["bpb"] for r in pilot["models"]
                       if (r["support_domain"], r["method"], r["peak_lr"]) == (domain, method, winner)]
                scores = [(math.fsum(old) / len(old), winner),
                          (math.fsum(r["dev"]["bpb"] for r in pair) / len(pair), neighbor)]
                selection[domain][method] = min(scores)[1]
                grid.extend(pair)
                print(json.dumps(dict(pilot_extension_domain=domain, method=method, candidates_mean_bpb=scores,
                                      selected_lr=selection[domain][method])), flush=True)
        save_json(publication, dict(extension_models=grid, selection=selection, first_selection=first_selection,
                                    first_pass_sha256=sha(first_pass.read_bytes()), first_pass_wall_s=pilot["wall_s"],
                                    extension_wall_s=monotonic() - started, scope="open learning-rate selection"))
        return
    pilot_path = PROTOCOL.with_name("b_selection.json")
    selected = json.loads(pilot_path.read_bytes())
    if selected["first_pass_sha256"] != sha(first_pass.read_bytes()):
        raise ValueError("Initial learning-rate fits differ from frozen selection input")
    selection = selected["selection"]
    started = monotonic()
    by_domain = {}
    timings = {}
    for domain in DOMAINS:
        domain_start = monotonic()
        for seed in CFG["seeds"]:
            prep = monotonic()
            stream = support(domain, seed)
            prep = monotonic() - prep
            for arm in CFG["arms"]:
                for method in CFG["methods"]:
                    cell = f"grid/{domain}/{seed}/{arm}/{method}"
                    output = work / cell / "model.s20b"
                    receipt_path = output.with_name("receipt.json")
                    if receipt_path.exists():
                        receipt = json.loads(receipt_path.read_bytes())
                        load_model(scratch, receipt)
                    else:
                        receipt = fit_one(scratch, donors[str(seed)][arm], stream, domain, seed, method,
                                          selection[domain][method], CFG["support"]["steps"], output,
                                          batch_prep_s=prep)
                        save_json(receipt_path, receipt)
                    by_domain[cell] = receipt
            print(json.dumps(dict(completed_domain=domain, completed_seed=seed)), flush=True)
        timings[domain] = monotonic() - domain_start
    secondary_started = monotonic()
    cfg = CFG["secondary"]
    for seed in sorted(set(cfg["wider_seeds"]) | set(cfg["full_seeds"])):
        stream = support("pg_ops", seed)
        for arm in CFG["arms"]:
            for method in ("wider", "full"):
                if seed not in cfg[f"{method}_seeds"]:
                    continue
                lr = cfg["full_lr"] if method == "full" else selection["pg_ops"]["lowrank"]
                receipt = fit_one(scratch, donors[str(seed)][arm], stream, "pg_ops", seed, method,
                                  lr, CFG["support"]["steps"],
                                  work / "controls" / str(seed) / arm / f"{method}.s20b", cohort="controls")
                by_domain[receipt["id"]] = receipt
    seed = cfg["timed_seed"]
    prep = monotonic()
    stream = support("pg_ops", seed, max_steps=4096)
    prep = monotonic() - prep
    for arm in CFG["arms"]:
        for method in ("address", "lowrank"):
            receipt = fit_one(scratch, donors[str(seed)][arm], stream, "pg_ops", seed, method,
                              selection["pg_ops"][method], 4096,
                              work / "timed" / arm / f"{method}.s20b", cohort="timed",
                              cap_seconds=cfg["timed_seconds"], batch_prep_s=prep)
            by_domain[receipt["id"]] = receipt
    for seed in CFG["seeds"]:
        for arm in CFG["arms"]:
            receipt = frozen_record(scratch, seed, arm, donors[str(seed)][arm])
            by_domain[receipt["id"]] = receipt
    timings["secondary_and_frozen"] = monotonic() - secondary_started
    save_json(publication, dict(models=list(by_domain.values()), selection=selection, scope="train/dev only",
                                inputs=dict(protocol_sha256=sha(PROTOCOL.read_bytes()),
                                            donors_sha256=sha(input_path.read_bytes()),
                                            pilot_sha256=sha(pilot_path.read_bytes())),
                                wall_s=monotonic() - started, wall_s_by_stage=timings))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("smoke", "pilot", "pilot-extend", "grid"))
    parser.add_argument("publication")
    args = parser.parse_args()
    configure_runtime()
    scratch = Path(os.environ["S8_SCRATCH"])
    dest = safe_path(scratch, args.publication) if args.mode == "smoke" else Path(args.publication)
    train_grid(scratch, args.mode, dest)


if __name__ == "__main__":
    main()

"""Run one paired S19 A arm under s8_slot.py."""
from time import monotonic, time

PROGRAM_ENTRY = monotonic()

import argparse
from collections import Counter
from datetime import datetime
from math import log
from pathlib import Path
import json
import os

from a_inputs import INPUT_SHA, bind_inputs, digest, training_windows

bind_inputs()
import numpy as np
import torch
from torch.nn import functional as F

from a_model import Plastic, tensor_sha
from a_score import score
from codec_s17 import check_roundtrip, encode
from runtime_s17 import atomic_json, guard, initialize, scratch_dir, sha
from a_restore import restore

HERE = Path(__file__).resolve().parent
PROTOCOL_PATH = HERE / "a_protocol.json"
DEADLINE = datetime.fromisoformat("2027-01-01T22:53:37+00:00").timestamp()
TRAINER_FILES = ("a_train.py", "a_inputs.py", "a_protocol.json", "a_model.py", "a_score.py", "a_restore.py")


class Batches:
    def __init__(self, train, seed):
        self.train = train
        self.n = len(train)
        self.rng = np.random.default_rng(np.random.SeedSequence([19, seed]))
        self.order = np.empty(0, dtype=np.int64)
        self.cursor = 0
        self.count = 0
        from hashlib import sha256
        self.hash = sha256()

    def next(self, batch_size):
        remaining = self.n - self.cursor if len(self.order) else 0
        if remaining < batch_size:
            tail = self.order[self.cursor:]
            self.order = self.rng.permutation(self.n)
            self.cursor = batch_size - len(tail)
            picked = np.concatenate((tail, self.order[:self.cursor]))
        else:
            picked = self.order[self.cursor:self.cursor + batch_size]
            self.cursor += batch_size
        self.hash.update(picked.astype("<u4", copy=False).tobytes())
        self.count += batch_size
        return torch.from_numpy(self.train[picked].astype(np.int64))


def build_optimizer(model, settings):
    groups = {"dense_scale": [part for part in model.core.parameters() if part.requires_grad],
              "address": [part.logits for part in model.core.projection_modules() if part.logits is not None],
              "shared_book": [model.shared] if model.shared.requires_grad else [],
              "private_book": [model.private] if model.private.requires_grad else [],
              "edge": [model.edge] if model.edge.requires_grad else []}
    address_ids = {id(item) for item in groups["address"]}
    groups["dense_scale"] = [item for item in groups["dense_scale"] if id(item) not in address_ids]
    return torch.optim.AdamW([{"params": params, "name": name} for name, params in groups.items() if params],
                             lr=settings["learning_rates"][0], weight_decay=settings["weight_decay"])


def frozen_state(model, optimizer):
    fixed = {"core_reference_bank": model.core.bank}
    if model.arm == "frozen_book":
        fixed.update(shared_book=model.shared, private_book=model.private)
    if model.arm in ("static", "local", "frozen_edges"):
        fixed["edge_scores"] = model.edge
    live = {id(p) for group in optimizer.param_groups for p in group["params"]}
    if any(id(p) in live or p in optimizer.state or p.grad is not None for p in fixed.values()):
        raise ValueError("Frozen parameter exposed to gradients or AdamW")
    tensors = {label: tensor_sha(tensor) for label, tensor in fixed.items()}
    if not model.edit_edges:
        tensors["router"] = tensor_sha(model.core.router)
    if model.arm == "frozen_addresses":
        if any(p.logits is not None for p in model.core.projection_modules()):
            raise ValueError("Frozen addresses unexpectedly have learned scores")
        tensors["addresses"] = tensor_sha(model.core.hard_ids())
    return tensors


def model_bytes(model, path):
    from runtime_s17 import scratch_path

    raw, sections = encode(model.package())
    path = scratch_path(path)
    guard(len(raw))
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        stream.write(raw)
    tmp.replace(path)
    if path.stat().st_size != sum(sections.values()):
        raise ValueError("Serialized size did not match the ledger")
    return {"name": path.name, "sha256": digest(raw), "bytes": len(raw), "sections": sections}


def optimizer_ledger(optimizer, exposure):
    records = {}
    for group in optimizer.param_groups:
        states = [optimizer.state[p] for p in group["params"]]
        steps = {int(state["step"]) if "step" in state else 0 for state in states}
        if len(steps) != 1 or next(iter(steps)) != exposure[group["name"]]["steps"]:
            raise ValueError("Recorded steps disagree with AdamW")
        moments = sum(value.nelement() * value.element_size() for state in states
                      for key, value in state.items() if key in ("exp_avg", "exp_avg_sq"))
        state_bytes = sum(value.nelement() * value.element_size()
                          for state in states for value in state.values())
        records[group["name"]] = {**exposure[group["name"]], "adamw_moments_bytes": moments,
                                   "adamw_total_state_bytes": state_bytes,
                                   "trainable_scalars": sum(p.numel() for p in group["params"])}
    return records


def arm_run(args, settings, runpath):
    from model_s17 import SEQ

    train, dev, reserved = training_windows()
    train_windows = train.values
    panel_info = {"train": train.inventory, "dev": dev.inventory, "full_dev_grid": reserved.inventory}
    del train, reserved
    torch.manual_seed(args.seed)
    model = Plastic(args.arm, settings)
    optimizer = build_optimizer(model, settings)
    batch_size = settings["batch_windows"]
    order = Batches(train_windows, args.seed)
    probe = torch.from_numpy(train_windows[:batch_size, :-1].astype(np.int64))
    initial_frozen = frozen_state(model, optimizer)
    with torch.no_grad():
        original_logits = model.core(probe)
        hard_logits = model(probe)
    with torch.enable_grad():
        if not torch.equal(model(probe), hard_logits) or not torch.equal(original_logits, hard_logits):
            raise ValueError("Surrogate startup changed hard logits")
    initial = {"probe_logits_sha256": tensor_sha(hard_logits), "hard_surrogate_exact": True,
               "package": model_bytes(model, runpath / "start.s19")}
    shifted = probe.clone()
    shifted[:, SEQ // 2:] = (shifted[:, SEQ // 2:] + 1) % 256
    with torch.no_grad():
        if not torch.equal(hard_logits[:, :SEQ // 2], model(shifted)[:, :SEQ // 2]):
            raise ValueError("A initial model is not causal")
    exposure = {group["name"]: {"steps": 0, "lr_sum": 0., "last_lr": None}
                for group in optimizer.param_groups}
    accumulated_edge = torch.zeros_like(model.edge)
    checkpoints = []
    by_seconds = args.series == "seconds"
    if by_seconds:
        marks = settings["seconds_checkpoints"]
    elif args.series == "pilot" or args.series == "short":
        marks = [96, 384] if args.series == "pilot" else [96]
    elif args.series == "rebuild":
        marks = [args.until_step]
    else:
        marks = settings["position_checkpoints"]
    train_time = 0.
    dev_time = 0.
    updates = 0
    window_loss = []
    receipt = {"seed": args.seed, "arm": args.arm, "series": args.series, "inputs_sha256": INPUT_SHA,
               "source_sha256": {name: sha(HERE / name) for name in TRAINER_FILES},
               "settings": settings, "panels": panel_info, "initial": initial,
               "initial_frozen_tensors_sha256": initial_frozen, "checkpoints": checkpoints,
               "configured_utc_deadline": DEADLINE, "interop_threads": torch.get_num_interop_threads()}
    setup_time = monotonic() - PROGRAM_ENTRY
    receipt["setup_seconds"] = setup_time
    receipt["admitted_program_entry_utc"] = time() - setup_time
    for mark in marks:
        while ((monotonic() - PROGRAM_ENTRY < mark - settings["time_export_reserve_seconds"])
               if by_seconds else updates < mark):
            tick = monotonic()
            if (updates % 128 == 0 and time() >= DEADLINE) or time() >= DEADLINE - 1:
                receipt["stopped_before_anchor"] = mark
                atomic_json(runpath / "receipt.json", receipt)
                raise TimeoutError("A computation deadline")
            updates += 1
            values = order.next(batch_size)
            optimizer.zero_grad(set_to_none=True)
            x, y = values[:, :-1], values[:, 1:]
            loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), settings["clip_norm"], error_if_nonfinite=True)
            edge_step = model.edit_edges and updates % model.edge_period == 0
            if model.edit_edges:
                accumulated_edge.add_(model.edge.grad, alpha=1 / model.edge_period)
                model.edge.grad = accumulated_edge.clone() if edge_step else None
                if edge_step:
                    accumulated_edge.zero_()
            index = (int(updates > settings["lr_first_through_step"])
                     + int(updates > settings["lr_second_through_step"]))
            common_lr = settings["learning_rates"][index]
            for group in optimizer.param_groups:
                name = group["name"]
                multiplier = 1
                if model.slow and name == "shared_book":
                    multiplier = settings["shared_lr_multiplier"]
                elif model.slow and name == "edge":
                    multiplier = (model.edge_period if args.arm == "matched_edges"
                                  else settings["edge_lr_multiplier"])
                rate = group["lr"] = common_lr * multiplier
                if name != "edge" or edge_step:
                    row = exposure[name]
                    row["steps"] += 1
                    row["lr_sum"] += rate
                    row["last_lr"] = rate
            optimizer.step()
            model.address_changes += model.core.retrace()
            if edge_step:
                model.update_edges()
            window_loss.append(float(loss.detach()))
            if len(window_loss) > 128:
                window_loss.pop(0)
            train_time += monotonic() - tick
        frozen = frozen_state(model, optimizer)
        if frozen != initial_frozen:
            raise ValueError("Frozen A tensor changed")
        path = runpath / f"mark-{mark}.s19"
        t0 = monotonic()
        package = model_bytes(model, path)
        t1 = monotonic()
        decoded = check_roundtrip(path, package)
        with torch.no_grad():
            hard = model(probe)
            if not torch.equal(decoded(probe), hard):
                raise ValueError("A serialized model changed hard logits")
        t2 = monotonic()
        elapsed = t2 - PROGRAM_ENTRY
        record = {"anchor": mark, "updates": updates, "target_bytes": updates * batch_size * SEQ,
                  "new_unique_target_bytes": min(order.count, len(train_windows)) * SEQ,
                  "batch_prefix_sha256": order.hash.hexdigest(), "charged_elapsed_s": elapsed - dev_time,
                  "actual_elapsed_s": elapsed, "train_loop_s": train_time,
                  "export_s": t1 - t0, "restore_probe_s": t2 - t1,
                  "training_trailing_128_bpb": sum(window_loss) / (log(2) * len(window_loss)),
                  "package": package, "hard_probe_logits_sha256": tensor_sha(hard),
                  "canonical_roundtrip_exact": True, "hard_roundtrip_logits_exact": True,
                  "frozen_tensors_sha256": frozen, "frozen_adamw_excluded": True,
                  "adamw": optimizer_ledger(optimizer, exposure), "topology": model.audit(),
                  "resources": guard()}
        checkpoints.append(record)
        if args.series == "positions":
            before_state = monotonic()
            state_path = runpath / f"trainstate-{mark}.pt"
            state_stage = state_path.with_suffix(".tmp")
            guard(16 * 1024**2)
            torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                        "edge_gradient_accumulator": accumulated_edge, "updates": updates,
                        "exposure": exposure, "address_changes": model.address_changes,
                        "graph_events": dict(model.graph_events), "torch_rng": torch.get_rng_state(),
                        "batch_rng": order.rng.bit_generator.state, "batch_epoch_order": order.order,
                        "batch_epoch_cursor": order.cursor, "batch_prefix_sha256": order.hash.hexdigest()},
                       state_stage)
            state_stage.replace(state_path)
            record["training_state"] = {"name": state_path.name, "bytes": state_path.stat().st_size,
                                        "sha256": sha(state_path),
                                        "save_and_hash_s": monotonic() - before_state}
        if not by_seconds:
            before = monotonic()
            record["wt_dev"] = score(decoded, dev)
            record["dev_score_s"] = monotonic() - before
            dev_time += record["dev_score_s"]
        atomic_json(runpath / "receipt.json", receipt)
        print(json.dumps({k: record[k] for k in ("anchor", "updates", "charged_elapsed_s", "package",
                                                "resources")}), flush=True)
    if by_seconds:
        for record in checkpoints:
            before = monotonic()
            path = runpath / record["package"]["name"]
            decoded = check_roundtrip(path, record["package"])
            record["wt_dev"] = score(decoded, dev)
            record["dev_score_s"] = monotonic() - before
    if args.expected_sha and checkpoints[-1]["package"]["sha256"] != args.expected_sha:
        raise ValueError("Replay payload does not match the pinned SHA")
    if args.series == "rebuild":
        editable, pack = restore(path, checkpoints[-1]["package"]["sha256"], learned=True)
        with torch.no_grad():
            if not torch.equal(editable(probe), decoded(probe)):
                raise ValueError("Editable restoration changed hard logits")
        checkpoints[-1]["editable_restore_exact"] = True
        checkpoints[-1]["editable_route_shape"] = list(pack.router.shape)
    receipt["completed"] = True
    receipt["overall_wall_seconds"] = monotonic() - PROGRAM_ENTRY
    atomic_json(runpath / "receipt.json", receipt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("series", choices=("pilot", "short", "positions", "seconds", "rebuild"))
    parser.add_argument("arm")
    parser.add_argument("seed", type=int)
    parser.add_argument("--label", default="a")
    parser.add_argument("--until-step", type=int)
    parser.add_argument("--expected-sha")
    args = parser.parse_args()
    settings = json.loads(PROTOCOL_PATH.read_bytes())
    if args.arm not in settings["arms"] + ["matched_edges"]:
        raise ValueError("Unknown A arm")
    if args.series == "rebuild" and not (args.until_step and args.expected_sha):
        raise ValueError("Rebuild requires a positive update count and pinned package SHA")
    if args.series == "pilot" and args.seed != settings["pilot_seed"]:
        raise ValueError("Wrong A pilot seed")
    scratch, _ = initialize()
    group = scratch_dir(scratch, "s19-" + args.label)
    runpath = group / f"{args.series}-{args.arm}-{args.seed}"
    runpath.mkdir(mode=0o700, exist_ok=False)
    arm_run(args, settings, runpath)


if __name__ == "__main__":
    main()

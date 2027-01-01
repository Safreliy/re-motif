"""Train B arms in the S8 slot, with paid position or time anchors."""
from time import monotonic

ENTRY = monotonic()

import argparse
from datetime import datetime, timezone
from itertools import product
import json
from pathlib import Path

from a_inputs import INPUT_SHA, digest
from a_score import score
from b_codec import PATCH, canonical, checked_read
from b_data import BatchStream, build_panels
from b_models import (build_arm, export_arm, frozen_fingerprints, optimizer_ledger, project,
                      same_tensor_bits)

import torch
from torch.nn import functional as F
from runtime_s17 import atomic_json, guard, initialize, scratch_dir

HERE = Path(__file__).resolve().parent
PROTOCOL_PATH = HERE / "b_protocol.json"
DONORS_PATH = HERE / "a_donors.json"


def protocol():
    return json.loads(PROTOCOL_PATH.read_bytes())


def donor(donors, seed, scratch):
    entry = donors["donors"][str(seed)]
    return scratch / entry["scratch_relative_path"], checked_read(entry, scratch)


def write_blob(path, raw, scratch):
    if path.exists():
        raise FileExistsError(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("xb") as output:
        output.write(raw)
    temp.replace(path)
    return {"scratch_relative_path": str(path.relative_to(scratch)),
            "bytes": len(raw), "sha256": digest(raw)}


def deadline(cfg):
    if datetime.now(timezone.utc) >= datetime.fromisoformat(cfg["deadline_utc"]):
        raise TimeoutError("B computation deadline reached")


def setup_arm(arm, donor_path, base, seed, cfg, probe, lr):
    reference, pack, ledger = canonical(base)
    model = build_arm(arm, donor_path, base, seed).train()
    names = {param: name for name, param in model.named_parameters() if param.requires_grad}
    optimizer = torch.optim.AdamW(list(names), lr=lr, weight_decay=cfg["weight_decay"],
                                  betas=(0.9, 0.999), eps=1e-8, foreach=False)
    start = model(probe).detach()
    with torch.no_grad():
        expected = reference(probe)
    if not same_tensor_bits(start, expected):
        raise ValueError(f"Initial hard logits changed for B {arm}")
    if optimizer.state or not names:
        raise ValueError("B arm does not start with fresh AdamW")
    return model, pack, ledger, names, optimizer, frozen_fingerprints(model, arm)


def update(model, optimizer, batches, cfg, arm, names):
    batch = batches.take()
    x, y = batch[:, :-1], batch[:, 1:]
    optimizer.zero_grad(set_to_none=True)
    loss = F.cross_entropy(model(x).transpose(1, 2), y)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(list(names), cfg["clip_norm"], error_if_nonfinite=True)
    optimizer.step()
    if arm == "projected":
        return loss.detach(), project(model, cfg["projection_penalty"], cfg["projection_residual_clip"])
    if arm == "ste":
        return loss.detach(), model.retrace()
    return loss.detach(), 0


def run_arm(cfg, args, arm, domain, seed, batch_seed, train, dev, scratch, donors,
            folder, rate, anchors, entry):
    prep_start = monotonic()
    donor_path, base = donor(donors, seed, scratch)
    panel = train[domain]
    probe = torch.from_numpy(panel.values[:4, :-1].astype("int64"))
    model, base_pack, sections, names, optimizer, initial_hashes = setup_arm(
        arm, donor_path, base, batch_seed, cfg, probe, rate)
    batches = BatchStream(panel, batch_seed, cfg["domains"].index(domain), cfg["batch_windows"])
    mode = "positions" if args.mode in ("pilot", "replay") else args.mode
    domain_entry = prep_start - entry
    ready = monotonic() - entry
    updates = changes = 0
    lr_sum = 0.0
    loss = None
    receipts = []
    reserve = 0.35
    for anchor in anchors:
        start_train = monotonic()
        while (updates < anchor if mode == "positions" else monotonic() - entry < anchor - reserve):
            if updates % 64 == 0:
                deadline(cfg)
            lr = rate if updates + 1 < cfg["lr_second_from_update"] else rate * cfg["lr_second_multiplier"]
            optimizer.param_groups[0]["lr"] = lr
            loss, changed = update(model, optimizer, batches, cfg, arm, names)
            lr_sum += lr
            changes += changed
            updates += 1
        ended_train = monotonic()
        if updates == 0 or (receipts and updates <= receipts[-1]["updates"]):
            raise ValueError("B timed budget left no fresh training updates")
        state = optimizer_ledger(optimizer, names, updates)
        if any(parameter.grad is not None for parameter in model.parameters()
               if not parameter.requires_grad):
            raise ValueError("Frozen B parameter received a gradient")
        frozen_after = frozen_fingerprints(model, arm)
        if frozen_after != initial_hashes:
            raise ValueError("A frozen B tensor changed")
        export_start = monotonic()
        standalone, physical, model_eval, checks = export_arm(model, arm, base, base_pack, sections, probe)
        files = {}
        if folder is not None:
            guard(len(standalone) + (0 if physical is None else len(physical)))
            files["standalone"] = write_blob(folder / f"{anchor}.model", standalone, scratch)
            if physical is not None:
                files["patch"] = write_blob(folder / f"{anchor}.patch", physical, scratch)
            # Actually read paid bytes back from the on-disk files.
            if checked_read(files["standalone"], scratch) != standalone:
                raise ValueError("B standalone disk export mismatch")
            if physical is not None and checked_read(files["patch"], scratch) != physical:
                raise ValueError("B patch disk export mismatch")
        paid_s = monotonic() - entry
        export_s = monotonic() - export_start
        old_train = sum(item["training_segment_s"] for item in receipts)
        receipt = {
            "anchor": anchor, "series": mode, "arm": arm, "domain": domain, "seed": seed,
            "batch_seed": batch_seed, "updates": updates,
            "train_positions": updates * cfg["batch_windows"] * cfg["context_bytes"],
            "unique_train_window_targets": len(batches.seen) * cfg["context_bytes"],
            "batch_prefix_sha256": batches.batch_digest.hexdigest(),
            "initial_lr": rate, "last_lr": lr, "sum_lr": lr_sum,
            "train_last_mean_nll": loss.item(), "address_changes_accumulated": changes,
            "preparation_before_donor_s": domain_entry, "startup_through_optimizer_s": ready,
            "training_segment_s": ended_train - start_train,
            "training_cumulative_s": old_train + ended_train - start_train,
            "adamw": state, "export_and_restore_s": export_s, "paid_s": paid_s,
            "anchor_met": paid_s <= anchor if mode == "seconds" else updates == anchor,
            "patch_bytes": len(physical) if physical is not None else None,
            "patch_header_bytes": PATCH.size if physical is not None else None,
            "standalone_bytes": len(standalone), "standalone_sha256": digest(standalone),
            "patch_sha256": digest(physical) if physical is not None else None,
            "base_sha256": digest(base), "files": files, "checks": checks,
            "resources": {**guard(), "interop_threads": torch.get_num_interop_threads()},
            "frozen_tensor_sha256_before": initial_hashes,
            "frozen_tensor_sha256_after": frozen_after,
            "frozen_adamw_state_exact": True, "initial_hard_logits_exact": True,
        }
        receipts.append(receipt)
        if folder is not None:
            atomic_json(folder / f"{anchor}.json", receipt)
        print(json.dumps({key: receipt[key] for key in ("arm", "domain", "seed", "series",
                         "anchor", "updates", "paid_s", "patch_bytes", "anchor_met")}), flush=True)
        reserve = max(0.35, export_s * 2.5)
    if args.mode in ("pilot", "replay"):
        quality = score(model_eval, dev[domain]) if args.mode == "pilot" else None
        return receipts[-1], quality
    return receipts


def main():
    cfg = protocol()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("pilot", "positions", "seconds", "replay"))
    parser.add_argument("--namespace", default="s19-b-main")
    parser.add_argument("--arm", choices=cfg["arms"])
    parser.add_argument("--domain", choices=cfg["domains"][1:])
    parser.add_argument("--seed", type=int, choices=cfg["seeds"])
    parser.add_argument("--updates", type=int, default=96)
    parser.add_argument("--replay-pilot", type=Path)
    args = parser.parse_args()
    if args.mode != "pilot" and None in (args.arm, args.domain, args.seed):
        parser.error("--arm, --domain and --seed are required")
    deadline(cfg)
    scratch, _ = initialize()
    torch.manual_seed(19)
    donors = json.loads(DONORS_PATH.read_bytes())
    if donors["input_sha256"] != INPUT_SHA:
        raise ValueError("B donor manifest input SHA mismatch")
    root = scratch_dir(scratch, args.namespace)
    pilot_path = root / "pilot.json"
    if args.mode == "pilot" and pilot_path.exists():
        raise FileExistsError(pilot_path)
    train, dev, overlap = build_panels(cfg)
    if args.mode == "pilot":
        points = []
        for domain, arm, multiplier in product(cfg["domains"][1:], cfg["arms"],
                                               cfg["pilot_lr_multipliers"]):
            receipt, quality = run_arm(cfg, args, arm, domain, cfg["pilot_donor_seed"],
                                       cfg["pilot_batch_seed"], train, dev, scratch, donors, None,
                                       cfg["default_lr"][arm] * multiplier,
                                       [cfg["pilot_updates"]], monotonic())
            points.append({**{key: receipt[key] for key in ("arm", "domain", "seed", "batch_seed",
                            "initial_lr", "updates", "train_positions", "batch_prefix_sha256",
                            "paid_s", "resources", "standalone_sha256", "patch_sha256",
                            "adamw", "checks")}, "multiplier": multiplier,
                           "dev_bpb": quality["bits_per_byte"]})
            atomic_json(root / "pilot_progress.json", points)
        rates = {}
        for arm in cfg["arms"]:
            ranking = []
            for multiplier in cfg["pilot_lr_multipliers"]:
                observed = [point["dev_bpb"] for point in points
                            if point["arm"] == arm and point["multiplier"] == multiplier]
                ranking.append((sum(observed) / len(observed), multiplier))
            rates[arm] = cfg["default_lr"][arm] * min(ranking)[1]
        atomic_json(pilot_path, {"points": points, "rates": rates, "windows": overlap,
                                "protocol_sha256": digest(PROTOCOL_PATH.read_bytes()),
                                "input_sha256": INPUT_SHA,
                                "donors_sha256": digest(DONORS_PATH.read_bytes())})
        print(json.dumps({"pilot_selected_rates": rates}), flush=True)
        return
    if args.replay_pilot is not None and args.mode != "replay":
        parser.error("--replay-pilot is for replay only")
    frozen_lr = json.loads((args.replay_pilot or pilot_path).read_bytes())
    if (frozen_lr["protocol_sha256"] != digest(PROTOCOL_PATH.read_bytes())
            or frozen_lr["donors_sha256"] != digest(DONORS_PATH.read_bytes())):
        raise ValueError("B pilot configuration or donor changed")
    case = f"{args.mode}-{args.arm}-{args.domain}-{args.seed}"
    output = root / case
    output.mkdir(mode=0o700, exist_ok=False)
    anchors = [args.updates] if args.mode == "replay" else cfg[
        "position_anchors" if args.mode == "positions" else "seconds_anchors"]
    result = run_arm(cfg, args, args.arm, args.domain, args.seed, args.seed, train, dev, scratch,
                     donors, output, frozen_lr["rates"][args.arm], anchors, ENTRY)
    if args.mode == "replay":
        atomic_json(output / "replay.json", result[0])


if __name__ == "__main__":
    main()

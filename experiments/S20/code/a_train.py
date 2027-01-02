"""Paired S20 private-grid pretraining with position-budget and elapsed-budget modes."""

import argparse
from copy import deepcopy
from datetime import datetime
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import resource
import time

STARTUP = time.monotonic()

import numpy as np
import torch
import torch.nn.functional as F

from a_base import (
    BASE_BYTES, CONTEXT, DEPTH, VOCAB, configure_runtime, q11, reencode, restore, rss_bytes, sha,
    tensor_sha,
)
from a_data import evaluate, prepare_open, setup

PROTOCOL = Path(__file__).with_name("a_protocol.json")
ARMS = (
    "early_reset", "late_reset", "early_continuous", "late_carry", "early_frozen_book",
    "early_fixed_map",
)


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def optimizer(net, bank, config):
    return torch.optim.AdamW(
        [*net.parameters(), *bank.parameters()],
        lr=config["lr"], betas=tuple(config["betas"]), eps=config["epsilon"],
        weight_decay=config["weight_decay"], foreach=False, fused=False,
    )


def opt_state(adam, net, bank):
    result = {}
    for scope, module in (("net", net), ("bank", bank)):
        states = [(key, adam.state.get(param, {})) for key, param in module.named_parameters()]
        digest = sha256()
        counts, sizes = {}, 0
        for name, state in states:
            if not state:
                continue
            counts[name] = int(state["step"])
            digest.update(name.encode() + b"\0")
            for field in ("step", "exp_avg", "exp_avg_sq"):
                value = state[field].detach().cpu().contiguous()
                sizes += value.numel() * value.element_size()
                digest.update(value.numpy().tobytes())
        result[scope] = dict(bytes=sizes, steps_by_parameter=counts, state_sha256=digest.hexdigest())
    result["total_bytes"] = result["net"]["bytes"] + result["bank"]["bytes"]
    return result


def train(seed, arm, args, config, train_pool, dev, dev_docs, output, setup_alloc):
    t0 = time.monotonic()
    historical_deadline = (datetime.fromisoformat(config["limits"]["historical_main_cutoff"])
                           .timestamp())
    if not args.replay and time.time() >= historical_deadline:
        raise RuntimeError("Stage A historical main computation cutoff has passed")

    torch.manual_seed(seed)
    net = q11.Net(DEPTH, config["architecture"]["dropout"])
    source = q11.initial(DEPTH, config["architecture"]["ffn"])
    initial_net_sha = tensor_sha(net.state_dict().values())
    initial_ffn_sha = tensor_sha([source])
    early = arm.startswith("early")
    bank = q11.Bank("private" if early else "postvq", DEPTH, source.clone(), grid=True)
    assert tensor_sha([bank.coord if early else bank.w]) == initial_ffn_sha
    if arm == "early_frozen_book":
        bank.book.requires_grad_(False)
    if arm == "early_fixed_map":
        bank.maps.requires_grad_(False)
    torch.manual_seed(seed + 10_000_000)
    opt_config = config["optimizer"]
    adam = optimizer(net, bank, opt_config)
    init_s = time.monotonic() - t0

    rng = np.random.default_rng(seed + 20_000_000)
    batch_size = config["batch_size"]
    order = np.empty(0, dtype=np.int64)
    seen = np.zeros(len(train_pool.data), dtype=np.bool_)
    archived = []
    positions_sha, batch_sha, lr_sha = sha256(), sha256(), sha256()
    first_batch = transition = None
    step, nll, dense_steps = 0, 0., 0
    train_start = time.monotonic()
    time_target = args.seconds * config["time_companion"]["training_fraction_of_cap"]
    checkpoints = []
    while True:
        elapsed = time.monotonic() - train_start + init_s + setup_alloc
        frac = step / args.steps if args.steps else elapsed / time_target
        if frac >= 1.:
            break
        if not args.replay and step % 128 == 0 and time.time() >= historical_deadline:
            raise RuntimeError("Historical cutoff reached before completing this arm")
        if transition is None and frac >= config["assembly"]["conversion_fraction"]:
            changed_at = time.monotonic()
            before = opt_state(adam, net, bank)
            previous_kind = bank.kind
            if not early:
                dense_steps = step
                source_before = tensor_sha([bank.w])
                bank = q11.Bank("private", DEPTH, bank.w.detach().clone(), grid=True)
                assert tensor_sha([bank.coord]) == source_before
            if arm != "early_continuous":
                next_adam = optimizer(net, bank, opt_config)
                if arm == "late_carry":
                    for param in net.parameters():
                        next_adam.state[param] = adam.state[param]
                adam = next_adam
            after = opt_state(adam, net, bank)
            if arm == "late_carry":
                assert before["net"] == after["net"] and after["bank"]["bytes"] == 0
            elif arm == "early_continuous":
                assert before == after
            else:
                assert after["total_bytes"] == 0
            transition = dict(
                after_steps=step, after_targets=step * batch_size * CONTEXT,
                from_kind=previous_kind, to_kind=bank.kind, optimizer_before=before,
                optimizer_after=after, position_prefix_sha256=positions_sha.hexdigest(),
                batch_prefix_sha256=batch_sha.hexdigest(),
                seconds=time.monotonic() - changed_at,
            )
            if not early:
                transition["source_projection_sha256"] = source_before

        if len(order) < batch_size:
            order = np.concatenate((order, rng.permutation(len(train_pool.data))))
        idx, order = order[:batch_size], order[batch_size:]
        seen[idx] = True
        positions = train_pool.positions[idx]
        archived.append(positions)
        positions_sha.update(positions.tobytes())
        batch_sha.update(train_pool.data[idx].tobytes())
        z = train_pool.take(idx)
        if first_batch is None:
            first_batch = z.clone()
        floor = opt_config["cosine_floor_factor"]
        lr = (opt_config["lr"] * min((frac + 0.005) / opt_config["warmup_fraction"], 1.)
              * (floor + (1. - floor) * 0.5 * (1. + math.cos(math.pi * frac))))
        lr_sha.update(np.array(lr, dtype="<f8").tobytes())
        adam.param_groups[0]["lr"] = lr
        adam.zero_grad(set_to_none=True)
        pred = net(z[:, :-1], bank())
        loss = F.cross_entropy(pred.flatten(0, 1), z[:, 1:].reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_([*net.parameters(), *bank.parameters()],
                                       opt_config["clip_global_norm"], error_if_nonfinite=True)
        adam.step()
        step += 1
        nll += float(loss.detach()) * batch_size * CONTEXT
        if step == 1 or step % 512 == 0:
            checkpoints.append([step, float(loss.detach()), lr, time.monotonic() - t0])
    if transition is None or bank.kind != "private":
        raise RuntimeError("The declared conversion point was never reached")

    train_s = time.monotonic() - train_start
    last_optimizer = opt_state(adam, net, bank)
    files = output / f"{seed}-{arm}"
    files.mkdir()
    base_path = files / "base.s20"
    with torch.no_grad():
        blob, ledger, reference = q11.export(net, bank, VOCAB)
        expected_parts = bank(export=True)
        weight_sha = tensor_sha([reference])
        assert len(blob) == BASE_BYTES == sum(ledger.values())
        base_path.write_bytes(blob)
        base_sha = sha(blob)
        after_export = time.monotonic()
        decoded = restore(base_path, base_sha)
        assert torch.equal(decoded.weights, reference)
        for got, want in zip((decoded.indices, decoded.book, decoded.maps), expected_parts[:3], strict=True):
            assert torch.equal(got, want)
        for got, want in zip(decoded.net.state_dict().values(), net.state_dict().values(), strict=True):
            assert torch.equal(got, want.half().float())
        roundtrip, roundtrip_ledger = reencode(decoded)
        assert roundtrip == blob and roundtrip_ledger == ledger
        x = first_batch[:, :-1]
        export_net = deepcopy(net).eval().half().float()
        direct_logits = export_net(x, reference)
        assert torch.equal(direct_logits, decoded.net(x, decoded.weights))
        logits_sha = tensor_sha([direct_logits])
        hist = torch.zeros((*decoded.indices.shape[:2], 16), dtype=torch.int32)
        hist.scatter_add_(2, decoded.indices.long(), torch.ones_like(decoded.indices, dtype=torch.int32))
        code_use = float((hist > 0).float().mean())
    paid_s = time.monotonic() - t0 + setup_alloc
    if args.seconds and paid_s > args.seconds:
        raise RuntimeError(f"Equal cap exceeded by {arm}: {paid_s:.3f}s > {args.seconds}s")

    archive = np.concatenate(archived)
    assert sha(archive.tobytes()) == positions_sha.hexdigest()
    np.save(files / "positions.npy", archive, allow_pickle=False)
    optimizer_path = files / "optimizer.pt"
    torch.save(adam.state_dict(), optimizer_path)
    optimizer_file_bytes = optimizer_path.stat().st_size
    optimizer_file_sha = sha(optimizer_path.read_bytes())
    after_provenance = time.monotonic()
    if args.train_only:
        dev_metrics = None
    else:
        dev_metrics = evaluate(decoded, dev, dev_docs)
    dev_s = time.monotonic() - after_provenance
    root = Path(os.environ["S8_SCRATCH"])
    item = dict(
        arm=arm, seed=seed, cap_seconds=args.seconds, steps=step, dense_steps=dense_steps,
        target_bytes=step * batch_size * CONTEXT, input_bytes=step * batch_size * CONTEXT,
        distinct_windows=int(seen.sum()), repeated_windows=step * batch_size - int(seen.sum()),
        eligible_train_windows=train_pool.eligible, train_windows=len(seen),
        eligible_train_target_bytes=len(seen) * CONTEXT,
        effective_pool_passes=step * batch_size / len(seen),
        order_sha256=positions_sha.hexdigest(), batch_sha256=batch_sha.hexdigest(),
        lr_sha256=lr_sha.hexdigest(), initial_net_sha256=initial_net_sha,
        initial_ffn_sha256=initial_ffn_sha,
        transition=transition, optimizer_final=last_optimizer,
        optimizer_file_bytes=optimizer_file_bytes, optimizer_file_sha256=optimizer_file_sha,
        optimizer_scratch_relative_path=str(optimizer_path.relative_to(root)),
        positions_scratch_relative_path=str((files / "positions.npy").relative_to(root)),
        train_bpb=nll / (step * batch_size * CONTEXT * math.log(2)),
        dev=dev_metrics, train_trace=checkpoints,
        code_fraction_used=code_use, file_bytes=len(blob), file_sha256=base_sha, ledger=ledger,
        scratch_relative_path=str(base_path.relative_to(root)), decoded_ffn_sha256=weight_sha,
        non_address_sha256=decoded.non_address_sha256, restored_logits_sha256=logits_sha,
        exact_base_roundtrip=True, exact_reloaded_logits=True,
        costs=dict(paid_seconds=paid_s, setup_share_seconds=setup_alloc, init_seconds=init_s,
                   training_transition_included_seconds=train_s,
                   conversion_seconds=transition["seconds"] if not early else 0.,
                   export_and_write_seconds=after_export - train_start - train_s,
                   reload_and_checks_seconds=paid_s - setup_alloc - (after_export - t0),
                   dev_seconds=dev_s, provenance_seconds=after_provenance - t0 - paid_s + setup_alloc,
                   total_seconds=setup_alloc + time.monotonic() - t0, job_peak_rss_bytes=rss_bytes()),
    )
    write_json(files / "receipt.json", item)
    print(json.dumps({key: item[key] for key in
                      ("arm", "seed", "steps", "file_sha256", "train_bpb", "costs")}), flush=True)
    return item


def check_pair(rows, config):
    matched = {}
    for row in rows:
        key = row["seed"]
        if key not in matched:
            matched[key] = row
            continue
        first = matched[key]
        common = ["initial_net_sha256", "initial_ffn_sha256", "file_bytes", "ledger"]
        if row["cap_seconds"] == 0:
            common += ["target_bytes", "order_sha256", "lr_sha256", "batch_sha256"]
            assert row["transition"]["after_steps"] * 4 == row["steps"] * 3
        for field in common:
            assert first[field] == row[field], (key, field)
    assert all(row["costs"]["job_peak_rss_bytes"] <= config["limits"]["rss_bytes"] for row in rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label", help="A fresh scratch directory label below s20-a")
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--arms", nargs="+", choices=ARMS, required=True)
    budget = parser.add_mutually_exclusive_group(required=True)
    budget.add_argument("--steps", type=int, default=0)
    budget.add_argument("--seconds", type=float, default=0)
    parser.add_argument("--train-only", action="store_true")
    parser.add_argument("--receipt", type=Path)
    parser.add_argument("--roster", type=Path)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    if Path(args.label).name != args.label or args.label in ("", ".", ".."):
        parser.error("Expected a single directory name")
    if args.steps and (args.steps < 4 or args.steps % 4):
        parser.error("--steps must be a positive multiple of four")
    if args.seconds and args.seconds < 30:
        parser.error("--seconds must be at least 30 for paid setup and conversion")
    if args.replay and (not args.train_only or args.seconds or args.steps > 8192):
        parser.error("Replay requires a train-only position run of at most 8192 steps")
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.arms)) != len(args.arms):
        parser.error("Duplicate seed or arm")

    configure_runtime()
    root = Path(os.environ["S8_SCRATCH"])
    config = json.loads(PROTOCOL.read_text())
    rss_limit = config["limits"]["rss_bytes"]
    soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    resource.setrlimit(resource.RLIMIT_AS, (min(x for x in (soft, hard, rss_limit) if x >= 0), hard))
    output = root / "s20-a" / args.label
    output.mkdir(parents=True)
    train_pool, dev, dev_docs = setup()
    if args.roster:
        roster, repeats = prepare_open()
        write_json(args.roster, dict(
            scope="open train and dev only", domains=roster, exact_duplicate_documents=repeats,
            wt_window_stats=dict(train=vars_stats(train_pool), dev=vars_stats(dev)),
        ))
    setup_alloc = (time.monotonic() - STARTUP) / (len(args.seeds) * len(args.arms))
    rows = []
    for idx, seed in enumerate(args.seeds):
        # Alternate wall-clock ordering by seed position.
        arms = list(reversed(args.arms)) if idx % 2 else args.arms
        for arm in arms:
            rows.append(train(seed, arm, args, config, train_pool, dev, dev_docs, output, setup_alloc))
            used = sum(path.stat().st_size for path in (root / "s20-a").rglob("*") if path.is_file())
            if used > config["limits"]["scratch_bytes"]:
                raise RuntimeError("Stage A aggregate scratch bound exceeded")
    check_pair(rows, config)
    receipt = dict(protocol_sha256=sha(PROTOCOL.read_bytes()), torch_version=str(torch.__version__),
                   numpy_version=np.__version__, label=args.label, runs=rows,
                   train=vars_stats(train_pool), dev=vars_stats(dev),
                   total_seconds=time.monotonic() - STARTUP, stage_a_scratch_bytes=used)
    write_json(output / "receipt.json", receipt)
    if args.receipt:
        write_json(args.receipt, receipt)


def vars_stats(pool):
    return dict(eligible_windows=pool.eligible, excluded_exact_windows=pool.duplicates,
                retained_windows=pool.selected, position_table_sha256=sha(pool.positions.tobytes()))


if __name__ == "__main__":
    main()

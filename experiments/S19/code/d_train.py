"""One CPU slot for full-model Qwen3 CE, paired train streams and deployment checks."""
import argparse
from contextlib import contextmanager
import faulthandler
from hashlib import sha256
import json
import math
from pathlib import Path
from time import monotonic, time

from a_inputs import INPUT_SHA, digest
from d_qwen import (Mount, PrefixCache, QWEN, adamw_bytes, load_model, losses, nearest, panel_metadata,
                    panels, protocol, read_payload, score, start, tensor_sha, tiled, write_payload)


class Adapter:
    def __init__(self, mount, kind, seed, cfg):
        import torch

        self.mount, self.kind = mount, kind
        if kind == "address":
            self.proxy = (tiled(mount.native, cfg) / mount.scales).requires_grad_()
            self.parameters = [self.proxy]
        else:
            n, rows, columns = mount.shape
            rank = cfg["lora_rank_per_projection"]
            rng = torch.Generator().manual_seed(seed)
            bound = 1 / math.sqrt(columns)
            self.a = torch.empty((n, rank, columns)).uniform_(-bound, bound, generator=rng).requires_grad_()
            self.b = torch.zeros((n, rows, rank), requires_grad=True)
            self.parameters = [self.a, self.b]

    def state(self):
        if self.kind == "address":
            return nearest(self.proxy.detach(), self.mount.bank)
        return [p.detach().half() for p in self.parameters]

    def weights(self):
        if self.kind == "address":
            hard = self.mount.bank[self.state()]
            ste = hard + (self.proxy - self.proxy.detach())
            return (ste * self.mount.scales).reshape(self.mount.shape).bfloat16()
        a, b = (p.detach().half().float() + (p - p.detach()) for p in self.parameters)
        base = self.mount.native if self.kind == "native_lora" else self.mount.vq
        return (base.float() + b @ a).bfloat16()


@contextmanager
def train_weights(mount, weights):
    import torch
    from torch.nn.functional import linear

    def forwarding(layer, rows):
        def forward(inputs):
            weight = torch.cat((rows, layer.weight[mount.rows:]))
            return linear(inputs, weight)
        return forward

    for layer, rows in zip(mount.parts, weights, strict=True):
        if "forward" in layer.__dict__:
            raise RuntimeError("Unexpected existing projection override")
        layer.forward = forwarding(layer, rows)
    try:
        yield
    finally:
        for layer in mount.parts:
            del layer.forward


class Schedule:
    def __init__(self, train, seed, batch):
        import numpy as np

        self.train, self.batch = train, batch
        self.rng = np.random.default_rng(np.random.SeedSequence([19, 27, seed]))
        self.order, self.cursor = [], 0
        self.sequence, self.used = sha256(), set()

    def take(self):
        import torch

        if self.cursor + self.batch > len(self.order):
            self.order = self.rng.permutation(len(self.train))
            self.cursor = 0
        batch = [self.train[i] for i in self.order[self.cursor:self.cursor + self.batch]]
        self.cursor += self.batch
        for win in batch:
            self.sequence.update(bytes.fromhex(win.fingerprint))
            self.used.add(win.fingerprint)
        return torch.stack([win.tokens for win in batch])


def metric_only(metric):
    return {k: v for k, v in metric.items() if k != "documents"}


def event(name, **fields):
    print(json.dumps({"event": name, **fields}), flush=True)


def run_arm(mount, cache, train, evaluation, destination, cfg, kind, setting, seed, marks,
            common_seconds):
    import torch
    from runtime_s17 import deadline, guard

    arm_started = monotonic()
    base = mount.native if kind == "native_lora" else mount.vq
    mount.assign(base)
    optim_seconds = export_seconds = restore_seconds = step_seconds = 0.0
    paid_prefix_seconds = cached_train_seconds = 0.0
    schedule = Schedule(train, seed, cfg["batch_windows"])
    adapter = Adapter(mount, kind, seed, cfg)
    rate = cfg["lr_grid"][kind][setting]
    optimizer = torch.optim.AdamW(adapter.parameters, lr=rate, betas=cfg["adamw_betas"],
                                  weight_decay=cfg["weight_decay"], foreach=False)
    probe = evaluation[cfg["train_domain"]][0].tokens.unsqueeze(0)
    probe_prefix = cache.prefix(probe)
    with torch.no_grad():
        base_logits = mount.logits(probe)
        if not torch.equal(base_logits, cache.logits(probe_prefix)):
            raise AssertionError("Cached causal forward differs from full Qwen3 base logits")
        with train_weights(mount, adapter.weights()):
            initial_logits = cache.logits(probe_prefix)
        if not torch.equal(initial_logits, base_logits):
            raise AssertionError("Surrogate changes step-zero BF16 hard logits")
    setup_seconds = monotonic() - arm_started
    event("paired_arm_started", arm=kind, setting=setting, seed=seed, setup_seconds=setup_seconds)
    snapshots = []
    for step in range(1, marks[-1] + 1):
        tick = monotonic()
        optimizer.zero_grad(set_to_none=True)
        tokens = schedule.take()
        prep_tick = monotonic()
        prefix = cache.prefix(tokens)
        cached_train_seconds += monotonic() - prep_tick
        paid_prefix_seconds += prefix[-1]
        with train_weights(mount, adapter.weights()):
            loss = losses(cache.logits(prefix, training=True), tokens).mean()
        if not loss.isfinite():
            raise ArithmeticError("Nonfinite Qwen training CE")
        loss.backward()
        opt_tick = monotonic()
        optimizer.step()
        optim_seconds += monotonic() - opt_tick
        step_seconds += monotonic() - tick
        if step == 1 or step in marks:
            deadline()
            guard()
        if step == 1:
            event("first_update", arm=kind, setting=setting, seed=seed, step_seconds=step_seconds)
        if step not in marks:
            continue

        # Export physical inference bytes, reload from disk and compare the deployed logits.
        tick = monotonic()
        state = adapter.state()
        raw = mount.serialize_patch(kind, state)
        artifact = write_payload(destination, f"{seed}-{kind}-{setting}-{step}.s19d", raw)
        export_seconds += monotonic() - tick
        tick = monotonic()
        with torch.no_grad():
            with train_weights(mount, adapter.weights()):
                expected_logits = cache.logits(probe_prefix)
            restored_raw = read_payload(destination.parent, artifact)
            patched, sections = mount.deploy_patch(kind, restored_raw)
            if not torch.equal(cache.logits(probe_prefix), expected_logits):
                raise AssertionError("Qwen exported patch changed hard logits after reconstruction")
            if step == marks[-1] and not torch.equal(mount.logits(probe), expected_logits):
                raise AssertionError("Cached causal forward differs from full Qwen3 patch logits")
            if mount.serialize_patch(kind, state) != restored_raw:
                raise AssertionError("Roundtrip patch payload changed")
            mount.assign(base)
            if not torch.equal(cache.logits(probe_prefix), base_logits):
                raise AssertionError("Base logits changed after patch switch")
        restore_seconds += monotonic() - tick
        paid = (common_seconds + setup_seconds + step_seconds + export_seconds + restore_seconds
                + paid_prefix_seconds - cached_train_seconds)
        mount.assign(patched)
        domain = cfg["train_domain"]
        evaluated = {domain: score(mount, evaluation[domain], cfg["batch_windows"], cache)}
        mount.assign(base)
        key = f"{seed}/{kind}/{setting}/{step}"
        updates = {
            "key": key, "seed": seed, "method": kind, "setting": setting, "lr": rate,
            "update": step, "targets": step * cfg["batch_windows"] * cfg["window_targets"],
            "unique_targets": len(schedule.used) * cfg["window_targets"],
            "batch_sha256": schedule.sequence.hexdigest(), "train_last_nll_per_token": float(loss.detach()),
            "artifact": artifact, "artifact_sections": sections, "scores": evaluated,
            "paid_seconds": paid, "arm_start_s": setup_seconds, "train_wall_s": step_seconds,
            "charged_prefix_seconds": paid_prefix_seconds, "actual_prefix_cache_seconds": cached_train_seconds,
            "adamw_seconds": optim_seconds, "export_seconds": export_seconds, "restore_seconds": restore_seconds,
            "adamw_bytes": adamw_bytes(optimizer), "trainable_parameters": sum(p.numel() for p in adapter.parameters),
            "resource": guard(), "initial_logits_exact": True, "roundtrip_logits_exact": True,
            "full_qwen_patch_forward_verified": step == marks[-1],
            "roundtrip_payload_exact": True, "base_return_logits_exact": True,
            "mounted_rows_sha256": tensor_sha(patched),
            "changed_addresses": int((state != mount.ids).sum()) if kind == "address" else None,
        }
        snapshots.append(updates)
        print(json.dumps({k: v for k, v in updates.items() if k != "scores"}), flush=True)
    mount.assign(mount.native)
    return snapshots, monotonic() - arm_started


def emit_docs(output, records):
    import gzip

    with gzip.GzipFile(filename=str(output), mode="xb", mtime=0) as out:
        for key, values in records:
            for domain, metric in values.items():
                for row in metric["documents"]:
                    out.write((json.dumps({"key": key, "domain": domain, **row},
                                          separators=(",", ":"), allow_nan=False) + "\n").encode())


def select(rows, cfg):
    chosen = {}
    for seed in cfg["seeds"]:
        full = [r for r in rows if r["seed"] == seed]
        fixed = cfg["position_primary_updates"]
        paired = [r for r in full if r["update"] == fixed and r["method"] in ("address", "vq_lora")]
        cap = min(r["paid_seconds"] for r in paired)
        seed_result = {"time_cap_s": cap}
        for series in ("positions", "clock", "best_dev_intermediate"):
            seed_result[series] = {}
            for arm in cfg["lr_grid"]:
                allowed = [r for r in full if r["method"] == arm and
                           (series != "positions" or r["update"] == fixed) and
                           (series != "clock" or r["paid_seconds"] <= cap)]
                best = min(allowed, key=lambda row: (row["scores"][cfg["train_domain"]]["nll_per_token"],
                                                    row["update"], row["setting"]))
                seed_result[series][arm] = best["key"]
        chosen[str(seed)] = seed_result
    return chosen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("pilot", "main"))
    parser.add_argument("--scratch-name", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    docs_output = args.output.with_suffix(".jsonl.gz")
    if args.output.exists() or docs_output.exists():
        raise FileExistsError("Qwen output already exists")
    started = monotonic()
    utc_start = time()
    pilot = args.mode == "pilot"
    if pilot:
        faulthandler.dump_traceback_later(90, repeat=True)
    cfg = protocol()
    scratch, _ = start(cfg)
    from runtime_s17 import atomic_json, guard, scratch_dir, sha

    work = scratch_dir(scratch, args.scratch_name)
    if any(work.iterdir()):
        raise FileExistsError(f"Qwen experiment scratch is occupied: {work.name}")
    model, tokenizer = load_model(cfg)
    mount = Mount(model, cfg)
    event("qwen_loaded", seconds=monotonic() - started)
    train, validation, audit = panels(tokenizer, cfg, pilot=pilot)
    event("token_panels_ready", seconds=monotonic() - started)
    native_hash = tensor_sha(mount.native)
    tic = monotonic()
    bank_raw = mount.build()
    bank_fit_elapsed = monotonic() - tic
    tic = monotonic()
    bank = write_payload(work, "frozen-vq.s19d", bank_raw)
    bank_export_elapsed = monotonic() - tic
    tic = monotonic()
    mount.restore_vq(read_payload(scratch, bank))
    bank_load_elapsed = monotonic() - tic
    cache = PrefixCache(mount)
    cache.prepare_training()
    paid_common = monotonic() - started
    event("bank_ready", seconds=paid_common)
    # Verify physical VQ reload and preserve the frozen remainder including the mounted tails.
    before = mount.frozen_hashes()
    event("frozen_parameters_hashed", seconds=monotonic() - started)
    baseline = {}
    for kind, weights in (("bf16", mount.native), ("vq", mount.vq)):
        mount.assign(weights)
        baseline[kind] = {domain: score(mount, panel, cfg["batch_windows"], cache)
                          for domain, panel in validation.items()}
        event("baseline_scored", kind=kind, seconds=monotonic() - started)
    vq_fp = tensor_sha(mount.vq)
    delta = mount.vq.float() - mount.native.float()
    bank["sections"] = mount.bank_sections
    bank["loaded_rows_sha256"] = vq_fp
    checkpoints = []
    arms = {}
    seeds = [cfg["pilot_seed"]] if pilot else cfg["seeds"]
    methods = list(cfg["lr_grid"])[:2] if pilot else list(cfg["lr_grid"])
    marks = [cfg["pilot_updates"]] if pilot else cfg["checkpoints_updates"]
    for seed in seeds:
        order = methods if seed != 19307 else methods[::-1]
        for method in order:
            for setting in range(1 if pilot else len(cfg["lr_grid"][method])):
                points, wall = run_arm(mount, cache, train, validation, work, cfg, method,
                                       setting, seed, marks, paid_common)
                checkpoints.extend(points)
                arms[f"{seed}/{method}/{setting}"] = wall
                atomic_json(work / "progress.json", {"arms": arms, "checkpoints": [
                    {k: v for k, v in r.items() if k != "scores"} for r in checkpoints]})
    if mount.frozen_hashes() != before:
        raise AssertionError("A frozen Qwen3 tensor changed")
    if native_hash != tensor_sha(mount.native) or any(
            not (layer.weight[:mount.rows] == rows).all() for layer, rows in zip(mount.parts, mount.native, strict=True)):
        raise AssertionError("Native Qwen3 rows not restored exactly")
    selected = None if pilot else select(checkpoints, cfg)
    if selected is not None:
        keys = {key for seeded in selected.values()
                for series, chosen in seeded.items() if series != "time_cap_s"
                for key in chosen.values()}
        for row in checkpoints:
            if row["key"] in keys:
                raw = read_payload(scratch, row["artifact"])
                mount.deploy_patch(row["method"], raw)
                for domain, panel in validation.items():
                    if domain != cfg["train_domain"]:
                        row["scores"][domain] = score(mount, panel, cfg["batch_windows"], cache)
        mount.assign(mount.native)
        if mount.frozen_hashes() != before:
            raise AssertionError("Postselection scoring changed the Qwen3 frozen tensors")
    emit_docs(docs_output, list(baseline.items()) + [(r["key"], r["scores"]) for r in checkpoints])
    for r in checkpoints:
        r["scores"] = {domain: metric_only(metric) for domain, metric in r["scores"].items()}
    baseline = {key: {domain: metric_only(metric) for domain, metric in values.items()}
                for key, values in baseline.items()}
    atomic_json(args.output, {
        "mode": args.mode, "input_sha256": INPUT_SHA, "protocol_sha256": sha(Path(__file__).with_name("d_protocol.json")),
        "qwen_hashes": cfg["model_sha256"], "model_parameters": model.num_parameters(),
        "source_files_bytes": {name: (QWEN / name).stat().st_size for name in cfg["model_sha256"]},
        "native_mounted_bf16_bytes": mount.native.numel() * mount.native.element_size(),
        "native_rows_sha256": native_hash, "untouched_tensor_count": len(before),
        "untouched_tensors_fingerprint": digest(json.dumps(before, sort_keys=True).encode()),
        "untouched_hashes_exact": True, "native_restoration_exact": True,
        "bank": bank, "mounted_weight_mse": float(delta.square().mean()),
        "mounted_relative_l2": float(delta.norm() / mount.native.float().norm()),
        "common_start_s": paid_common, "bank_fit_s": bank_fit_elapsed, "bank_export_s": bank_export_elapsed,
        "bank_load_s": bank_load_elapsed, "training_panel": panel_metadata(train),
        "scoring_panels": {k: panel_metadata(v) for k, v in validation.items()},
        "exact_window_audit": audit, "baseline": baseline, "arms_wall_seconds": arms,
        "checkpoints": checkpoints, "selected": selected,
        "documents_sha256": sha(docs_output), "elapsed_s": monotonic() - started,
        "started_unix_utc": utc_start, "finished_unix_utc": time(), "resource": guard(),
    })
    faulthandler.cancel_dump_traceback_later()


if __name__ == "__main__":
    main()

"""Train C on de-duplicated S19 train prefixes and retain compact candidates."""
import argparse
from hashlib import sha256
import os
from pathlib import Path
from time import monotonic

from a_inputs import INPUT_SHA, bind_inputs, digest
from c_router import B_PROTOCOL, FAMILIES, PROTOCOL, decode, encode, features, protocol


def train_inputs(cfg):
    import json
    import numpy as np
    from b_data import build_panels

    train, dev, audit = build_panels(json.loads(B_PROTOCOL.read_bytes()))
    width = cfg["prefix_bytes"]
    prefixes = {
        domain: train[domain].values[:, :width]
        for domain in cfg["domains"]
    }
    dev_prefixes = {row.tobytes() for panel in dev.values() for row in panel.values[:, :width]}
    pool = {domain: np.unique(values, axis=0) for domain, values in prefixes.items()}
    overlaps = {domain: sum(row.tobytes() in dev_prefixes for row in values)
                for domain, values in pool.items()}
    return pool, {"full_grid_duplicates": audit,
                  "unique_train_prefixes": {domain: len(values) for domain, values in pool.items()},
                  "exact_prefix_overlap_with_scored_dev_before_sampling": overlaps}


def fit_one(cfg, pool, seed, updates):
    import numpy as np
    import torch
    from torch.nn import functional as func
    from runtime_s17 import deadline

    sample_rng = np.random.default_rng(np.random.SeedSequence([19, seed, 0]))
    batch_rng = np.random.default_rng(np.random.SeedSequence([19, seed, 1]))
    width, bins, per_domain = (cfg[k] for k in ("prefix_bytes", "feature_bins", "batch_each_domain"))
    count = min(cfg["max_train_windows_per_domain"], min(len(values) for values in pool.values()))
    if count < per_domain:
        raise ValueError("Insufficient balanced C train prefixes")
    selected = np.stack([values[sample_rng.choice(len(values), count, replace=False)]
                         for values in pool.values()])
    receipts, outputs = {}, {}
    for family in FAMILIES:
        started = monotonic()
        points = np.array([[features(row.tobytes(), family, width, bins) for row in panel]
                           for panel in selected], dtype=np.int64)
        feature_seconds = monotonic() - started
        fit_start = monotonic()
        adam_bytes, adam_seconds, batch_digest = 0, 0.0, None
        if family == "bigram_nb":
            table = np.stack([np.bincount(panel.ravel(), minlength=bins) for panel in points])
            counts = table + cfg["nb_additive_smoothing"]
            weights = np.log(counts / counts.sum(axis=1, keepdims=True))
            bias = np.zeros(4)
            passes, prefix_positions, unique_presented, last_loss = 1, 4 * count, 4 * count, None
        else:
            torch.manual_seed(seed)
            table = torch.nn.Parameter(torch.zeros(bins, 4))
            bias_param = torch.nn.Parameter(torch.zeros(4))
            opt = torch.optim.AdamW((table, bias_param), lr=cfg["adamw_lr"],
                                    weight_decay=cfg["adamw_weight_decay"], foreach=False)
            label = torch.arange(4).repeat_interleave(per_domain)
            panels = torch.from_numpy(points)
            presented = np.zeros((4, count), dtype=bool)
            order_hash = sha256()
            for step in range(updates):
                if step % 32 == 0:
                    deadline()
                sampled = batch_rng.integers(count, size=(4, per_domain))
                presented[np.arange(4)[:, None], sampled] = True
                order_hash.update(sampled.astype("<i4").tobytes())
                examples = panels[np.arange(4)[:, None], sampled].reshape(4 * per_domain, -1)
                opt.zero_grad(set_to_none=True)
                prediction = table[examples].sum(1) + bias_param
                loss = func.cross_entropy(prediction, label)
                loss.backward()
                adam_start = monotonic()
                opt.step()
                adam_seconds += monotonic() - adam_start
            adam_bytes = sum(tensor.numel() * tensor.element_size()
                             for state in opt.state.values() for tensor in state.values())
            weights = table.detach().T.numpy()
            bias = bias_param.detach().numpy()
            batch_digest = order_hash.hexdigest()
            passes, prefix_positions = updates, updates * 4 * per_domain
            unique_presented, last_loss = int(presented.sum()), float(loss.detach())
        fit_seconds = monotonic() - fit_start
        export_start = monotonic()
        raw = encode(family, cfg, weights, bias)
        restored = decode(raw, cfg, family)
        if encode(family, cfg, restored.weights, restored.bias) != raw:
            raise ValueError("C candidate wire roundtrip differs")
        exports_seconds = monotonic() - export_start
        outputs[family] = raw
        receipts[family] = {
            "train_updates": passes, "prefix_examples_presented": prefix_positions,
            "observed_byte_positions": prefix_positions * width,
            "unique_prefix_examples_presented": unique_presented,
            "last_minibatch_label_nll": last_loss, "adamw_state_bytes": adam_bytes,
            "adamw_step_seconds": adam_seconds, "batch_index_sha256": batch_digest,
            "feature_seconds": feature_seconds, "fit_seconds": fit_seconds,
            "encode_decode_seconds": exports_seconds, "router_bytes": len(raw),
            "candidate_sha256": digest(raw),
        }
    return outputs, {"seed": seed, "examples_per_domain": count,
                     "balanced_prefix_matrix_sha256": digest(selected.tobytes()), "families": receipts}


def stable_replay(receipt):
    return {
        "seed": receipt["seed"], "examples_per_domain": receipt["examples_per_domain"],
        "balanced_prefix_matrix_sha256": receipt["balanced_prefix_matrix_sha256"],
        "families": {family: {key: row[key] for key in
                              ("train_updates", "prefix_examples_presented", "observed_byte_positions",
                               "unique_prefix_examples_presented", "adamw_state_bytes",
                               "batch_index_sha256", "router_bytes", "candidate_sha256")}
                     for family, row in receipt["families"].items()},
    }


def main():
    started = monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("main", "pilot", "replay"))
    parser.add_argument("--replay-expect", type=Path)
    parser.add_argument("--replay-output", type=Path)
    args = parser.parse_args()
    cfg = protocol()
    if args.mode != "replay":
        os.environ["MOSAIC_S18_DEADLINE_UTC"] = cfg["deadline_utc"]
    bind_inputs()
    from runtime_s17 import atomic_json, guard, initialize, scratch_dir

    scratch, admission = initialize()
    preparation = monotonic()
    pool, audit = train_inputs(cfg)
    preparation_seconds = monotonic() - preparation
    out = scratch_dir(scratch, "s19-c")
    seeds = cfg["seeds"] if args.mode == "main" else [cfg["pilot_seed"]]
    updates = cfg["classifier_updates" if args.mode == "main" else args.mode + "_updates"]
    fits = []
    for seed in seeds:
        blobs, fit = fit_one(cfg, pool, seed, updates)
        if args.mode == "main":
            export_start = monotonic()
            for family, raw in blobs.items():
                path = out / f"candidate-{family}-{seed}.router"
                temporary = path.with_suffix(".tmp")
                temporary.write_bytes(raw)
                temporary.replace(path)
                if path.read_bytes() != raw:
                    raise ValueError("C candidate physical export differs")
            fit["candidate_physical_export_seconds"] = monotonic() - export_start
            fit["resources"] = guard()
        fits.append(fit)
        print({"mode": args.mode, "seed": seed, "families": list(blobs), "elapsed_s": monotonic() - started},
              flush=True)
    result = {"mode": args.mode, "input_sha256": INPUT_SHA, "protocol_sha256": digest(PROTOCOL.read_bytes()),
              "input_audit": audit, "fits": fits, "admission": admission,
              "preparation_seconds": preparation_seconds, "elapsed_s": monotonic() - started, "resources": guard()}
    if args.mode == "replay":
        import json

        stable = stable_replay(fits[0])
        if args.replay_expect and json.loads(args.replay_expect.read_bytes()) != stable:
            raise ValueError("C short train-replay differs from the pinned receipt")
        if args.replay_output:
            atomic_json(args.replay_output, stable)
        result["stable_replay"] = stable
    atomic_json(out / f"fit-{args.mode}.json", result)


if __name__ == "__main__":
    main()

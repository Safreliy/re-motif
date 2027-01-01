"""Single D holdout pass over fixed physical Qwen3 overlays."""
import argparse
import json
from pathlib import Path
from time import monotonic, time

from a_inputs import INPUT_SHA, digest
from d_lock import authorize
from d_qwen import Mount, PrefixCache, load_model, panel_metadata, panels, protocol, read_payload, score, start, tensor_sha
from d_stats import check_totals, read_cells, summarize
from d_train import emit_docs, metric_only


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shared_lock", type=Path)
    parser.add_argument("shared_lock_sha256")
    parser.add_argument("--output", type=Path, default=Path("s19/d_holdout.json"))
    args = parser.parse_args()
    started = monotonic()
    utc_start = time()
    frozen = authorize(args.shared_lock, args.shared_lock_sha256)
    cfg = protocol()
    scratch, _ = start(cfg)
    from runtime_s17 import atomic_json, deadline, guard, sha

    docs = args.output.with_suffix(".jsonl.gz")
    if args.output.exists() or docs.exists():
        raise FileExistsError("D holdout output already exists")
    model, tokenizer = load_model(cfg)
    mount = Mount(model, cfg)
    bank_raw = read_payload(scratch, frozen["bank"])
    mount.restore_vq(bank_raw)
    packages = {key: read_payload(scratch, value["artifact"]) for key, value in frozen["models"].items()}
    before = mount.frozen_hashes()
    if (digest(json.dumps(before, sort_keys=True).encode()) != frozen["untouched_tensors_fingerprint"]
            or tensor_sha(mount.native) != frozen["native_rows_sha256"]
            or tensor_sha(mount.vq) != frozen["bank"]["loaded_rows_sha256"]):
        raise ValueError("D frozen model rows or untouched parameter hash mismatch")
    once = scratch / f"s19-d-holdout-{args.shared_lock_sha256}"
    once.mkdir(mode=0o700, exist_ok=False)
    lock_fields = {"shared_lock_sha256": args.shared_lock_sha256, "d_lock_sha256": sha(Path(__file__).with_name("d_lock.json"))}
    atomic_json(once / "started.json", {**lock_fields, "started_unix_utc": utc_start})

    train, evaluation, audit = panels(tokenizer, cfg, auth=(args.shared_lock, args.shared_lock_sha256))
    import torch

    probe = torch.stack([win.tokens for win in train[:cfg["batch_windows"]]])
    del train
    cache = PrefixCache(mount)
    train_probe = cache.prefix(probe)

    def verified_score():
        with torch.no_grad():
            if not torch.equal(cache.logits(train_probe), mount.logits(probe)):
                raise AssertionError("D cached logits differ from complete Qwen3 logits on the train probe")
        return {domain: score(mount, panel, cfg["batch_windows"], cache)
                for domain, panel in evaluation.items()}

    baseline = {}
    for kind, weights in (("bf16", mount.native), ("vq", mount.vq)):
        mount.assign(weights)
        baseline[kind] = verified_score()
    metrics, load_costs = {}, {}
    for key, raw in packages.items():
        deadline()
        reference = frozen["models"][key]
        tick = monotonic()
        weights, sizes = mount.deploy_patch(reference["method"], raw)
        load_costs[key] = monotonic() - tick
        if tensor_sha(weights) != reference["mounted_rows_sha256"] or sizes != reference["artifact_sections"]:
            raise AssertionError("Holdout patch decode differs from the dev deployment")
        metrics[key] = verified_score()
        print(json.dumps({"key": key, "elapsed_s": monotonic() - started, **guard()}), flush=True)
    mount.assign(mount.native)
    if mount.frozen_hashes() != before:
        raise AssertionError("Holdout changed the Qwen3 frozen tensor hashes")

    emit_docs(docs, list(baseline.items()) + list(metrics.items()))
    all_points = {key: {d: metric_only(m) for d, m in values.items()}
                  for key, values in {**baseline, **metrics}.items()}
    cells = read_cells(docs)
    check_totals(cells, {(key, d): m for key, values in all_points.items() for d, m in values.items()})
    receipt = {
        **lock_fields, "split": "eval", "input_sha256": INPUT_SHA, "qwen_hashes": frozen["qwen_hashes"],
        "selection": frozen["selected"], "points": all_points, "contrasts": summarize(cells, frozen["selected"], cfg),
        "scoring_panels": {key: panel_metadata(panel) for key, panel in evaluation.items()},
        "exact_window_audit": audit, "patch_decode_and_switch_seconds": load_costs, "untouched_hashes_exact": True,
        "cached_logits_match_full_qwen_train_probe": True,
        "elapsed_s": monotonic() - started, "started_unix_utc": utc_start, "finished_unix_utc": time(),
        "resource": {**guard(), "interop_threads": torch.get_num_interop_threads()},
        "documents_sha256": sha(docs),
    }
    atomic_json(args.output, receipt)
    atomic_json(once / "completed.json", {"report_sha256": sha(args.output), "documents_sha256": sha(docs)})


if __name__ == "__main__":
    main()

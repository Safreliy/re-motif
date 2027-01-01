"""One-shot S19 WT holdout evaluation of the fixed A comparison grid."""
import argparse
import gzip
import json
from pathlib import Path

from a_collect import save_json
from a_inputs import INPUT_SHA, bind_inputs, digest, make_windows, training_windows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shared_lock", type=Path)
    parser.add_argument("shared_lock_sha256")
    parser.add_argument("--a-lock", type=Path, default=Path(__file__).with_name("a_lock.json"))
    parser.add_argument("--output", type=Path, default=Path("s19/a_holdout.json"))
    args = parser.parse_args()
    frozen = args.shared_lock.read_bytes()
    if digest(frozen) != args.shared_lock_sha256:
        raise ValueError("Shared S19 lock SHA mismatch")
    lock = json.loads(frozen)
    raw_a = args.a_lock.read_bytes()
    local_lock_sha = digest(raw_a)
    if lock.get("frozen_for_single_eval") is not True or lock.get("a_lock_sha256") != local_lock_sha:
        raise ValueError("The final S19 lock must bind a_lock.json before A holdout")
    a_lock = json.loads(raw_a)
    if a_lock["input_sha256"] != INPUT_SHA:
        raise ValueError("Frozen A input SHA mismatch")

    bind_inputs()
    from a_stats import aggregate, comparisons_for
    from codec_s17 import check_roundtrip
    from panel_s19 import load
    from runtime_s17 import guard, initialize, scratch_path, sha
    from a_score import score
    from time import monotonic

    scratch, _ = initialize()
    protocol = json.loads(Path(__file__).with_name("a_protocol.json").read_bytes())
    if sha(Path(__file__).with_name("a_protocol.json")) != a_lock["protocol_sha256"]:
        raise ValueError("Frozen A protocol SHA mismatch")
    for name, expected_sha in a_lock["eval_source_sha256"].items():
        if sha(Path(__file__).with_name(name)) != expected_sha:
            raise ValueError(f"Frozen A evaluation source changed: {name}")
    if args.output.exists() or args.output.with_suffix(".jsonl.gz").exists():
        raise FileExistsError("A holdout output already exists")
    verified = {}
    for item in a_lock["models"]:
        path = scratch_path(scratch / item["scratch_relative_path"])
        if path.stat().st_size != item["bytes"] or sha(path) != item["sha256"]:
            raise ValueError(f"Frozen A package changed: {item['key']}")
        verified[item["key"]] = path

    once = scratch / ("s19-a-holdout-" + args.shared_lock_sha256)
    once.mkdir(mode=0o700, exist_ok=False)
    started = monotonic()
    save_json(once / "started.json", {"a_lock_sha256": local_lock_sha,
                                     "shared_lock_sha256": args.shared_lock_sha256})
    train, dev, full_dev = training_windows()
    holdout_fingerprints_to_exclude = train.fingerprints | full_dev.fingerprints
    holdout_rows = load("wt", "eval", fixed_sha=args.shared_lock_sha256, lock_path=args.shared_lock)
    all_eval = make_windows(holdout_rows)
    eval_panel = make_windows(holdout_rows, limit=12, exclude=holdout_fingerprints_to_exclude)
    overlap = {
        "exact_full_eval_grid_deduplicated_windows": len(all_eval.fingerprints),
        "exact_full_train_retained_eval_grid_intersection": len(train.fingerprints & all_eval.fingerprints),
        "exact_full_dev_eval_grid_intersection": len(full_dev.fingerprints & all_eval.fingerprints),
        "scored_eval_windows_overlap_train_or_dev": len(holdout_fingerprints_to_exclude & eval_panel.fingerprints),
    }
    del train, dev, full_dev, all_eval, holdout_rows, holdout_fingerprints_to_exclude
    doc_output = args.output.with_suffix(".jsonl.gz")
    table, points = {}, []
    with gzip.GzipFile(filename=str(doc_output), mode="xb", mtime=0) as stream:
        for item in a_lock["models"]:
            inference = check_roundtrip(verified[item["key"]], item)
            before = monotonic()
            metric = score(inference, eval_panel)
            scored_seconds = monotonic() - before
            table.setdefault((item["series"], item["anchor"]), {})[item["seed"], item["arm"]] = metric
            points.append({**item, "wt_holdout": {k: v for k, v in metric.items() if k != "documents"},
                           "score_seconds": scored_seconds})
            for doc in metric["documents"]:
                stream.write((json.dumps({"key": item["key"], **doc}, separators=(",", ":")) + "\n").encode())
    contrasts = {}
    for (series, anchor), qualities in table.items():
        arms = protocol["arms"] if series == "positions" else protocol["time_series_arms"]
        contrasts.setdefault(series, {})[str(anchor)] = aggregate(
            qualities, protocol["seeds"], protocol, comparisons_for(series, arms))
    save_json(args.output, {"a_lock_sha256": local_lock_sha, "shared_lock_sha256": args.shared_lock_sha256,
                            "input_sha256": INPUT_SHA, "exact_window_audit": overlap,
                            "eval_panel": eval_panel.inventory, "points": points, "contrasts": contrasts,
                            "resources": guard(), "elapsed_s": monotonic() - started,
                            "documents_sha256": sha(doc_output)})
    save_json(once / "completed.json", {"report_sha256": sha(args.output),
                                       "documents_sha256": sha(doc_output)})


if __name__ == "__main__":
    main()

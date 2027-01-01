"""One authorized B holdout pass, after the common A–D lock exists."""
import argparse
import json
from pathlib import Path
from time import monotonic

from a_inputs import INPUT_SHA, digest

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shared_lock", type=Path)
    parser.add_argument("shared_lock_sha256")
    parser.add_argument("--b-lock", type=Path, default=HERE / "b_lock.json")
    parser.add_argument("--output", type=Path, default=Path("s19/b_holdout.json"))
    args = parser.parse_args()
    common_raw = args.shared_lock.read_bytes()
    b_raw = args.b_lock.read_bytes()
    b_hash = digest(b_raw)
    if digest(common_raw) != args.shared_lock_sha256:
        raise ValueError("Shared S19 lock SHA mismatch")
    common = json.loads(common_raw)
    if common.get("frozen_for_single_eval") is not True or common.get("b_lock_sha256") != b_hash:
        raise ValueError("The final S19 lock must bind b_lock.json before B holdout")
    frozen = json.loads(b_raw)
    if frozen["input_sha256"] != INPUT_SHA:
        raise ValueError("Frozen B input SHA mismatch")

    for name, expected in frozen["eval_source_sha256"].items():
        if Path(name).name != name or digest((HERE / name).read_bytes()) != expected:
            raise ValueError(f"Frozen B eval source changed: {name}")
    files = {"b_protocol.json": "protocol_sha256", "a_donors.json": "a_donors_sha256",
             "b_patches.json": "routes_sha256", "b_pilot.json": "pilot_sha256",
             "b_dev_docs.jsonl.gz": "dev_documents_sha256"}
    for path, field in files.items():
        if digest((HERE / path).read_bytes()) != frozen[field]:
            raise ValueError(f"Frozen B dependency failed: {path}")
    doc_path = args.output.with_suffix(".jsonl.gz")
    if args.output.exists() or doc_path.exists():
        raise FileExistsError("B holdout output already exists")

    from a_score import score
    from b_codec import checked_read
    from b_collect import doc_stream, scalar
    from b_data import build_panels
    from b_measure import load_view
    from b_stats import summarize
    from b_train import protocol
    from runtime_s17 import atomic_json, guard, initialize

    started = monotonic()
    scratch, _ = initialize()
    cfg = protocol()
    for item in frozen["models"]:
        for section in ("base", "standalone", "patch"):
            if section in item:
                checked_read(item[section], scratch)
    once = scratch / ("s19-b-holdout-" + args.shared_lock_sha256)
    once.mkdir(mode=0o700, exist_ok=False)
    atomic_json(once / "started.json", {"b_lock_sha256": b_hash,
                                      "shared_lock_sha256": args.shared_lock_sha256})
    _, windows, duplicate_audit = build_panels(cfg, (args.shared_lock, args.shared_lock_sha256))
    points, rows = [], {}
    for item in frozen["models"]:
        model, costs = load_view(item, scratch)
        for domain in item["score_domains"]:
            started_score = monotonic()
            quality = score(model, windows[domain])
            key = item["key"], domain
            if key in rows:
                raise ValueError("Duplicate B holdout scoring cell")
            rows[key] = quality
            points.append({"key": item["key"], "scored_domain": domain, **scalar(quality),
                           "score_seconds": monotonic() - started_score, "load": costs})
    doc_stream(doc_path, rows)
    summary = summarize(rows, frozen["selected"], frozen["primary_fixed"], cfg)
    atomic_json(args.output, {"split": "eval", "b_lock_sha256": b_hash,
                             "shared_lock_sha256": args.shared_lock_sha256, "input_sha256": INPUT_SHA,
                             "selected": frozen["selected"], "primary_fixed": frozen["primary_fixed"],
                             "exact_window_audit": duplicate_audit, "points": points,
                             "documents_sha256": digest(doc_path.read_bytes()), **summary,
                             "elapsed_s": monotonic() - started, "resources": guard()})
    atomic_json(once / "completed.json", {"report_sha256": digest(args.output.read_bytes()),
                                        "documents_sha256": digest(doc_path.read_bytes())})


if __name__ == "__main__":
    main()

"""Evaluate a fixed C router in the authorized S19 A–D holdout pass."""
import argparse
import json
import os
from pathlib import Path

from a_inputs import bind_inputs, digest
from c_router import HERE, protocol

LOCK = HERE / "c_lock.json"


def authorize(shared_path, expected):
    shared_raw = shared_path.read_bytes()
    if digest(shared_raw) != expected:
        raise ValueError("Shared S19 lock SHA mismatch")
    common = json.loads(shared_raw)
    if common.get("frozen_for_single_eval") is not True:
        raise ValueError("C needs the final shared S19 lock")
    lock_raw = LOCK.read_bytes()
    if common.get("c_lock_sha256") != digest(lock_raw):
        raise ValueError("Shared S19 lock does not bind the C lock")
    c_lock = json.loads(lock_raw)
    if common.get("b_lock_sha256") != c_lock["b_lock_sha256"]:
        raise ValueError("Shared S19 lock and C use different B patch banks")
    return c_lock


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shared_lock", type=Path)
    parser.add_argument("shared_lock_sha256")
    parser.add_argument("--output", type=Path, default=Path("s19/c_holdout.json"))
    args = parser.parse_args()
    frozen = authorize(args.shared_lock, args.shared_lock_sha256)
    cfg = protocol()
    os.environ["MOSAIC_S18_DEADLINE_UTC"] = cfg["deadline_utc"]
    bind_inputs()
    from c_run import evaluate
    from runtime_s17 import initialize

    scratch, _ = initialize()
    evaluate(cfg, scratch, args.output, args.output.with_suffix(".jsonl.gz"), frozen,
             (args.shared_lock, args.shared_lock_sha256))


if __name__ == "__main__":
    main()

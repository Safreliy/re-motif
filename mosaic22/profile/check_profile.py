"""Verify and summarize one sealed A profiling or batch probe."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import struct
import zipfile


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def output_sha(rows):
    flat = [value for part in rows for value in part]
    return sha(struct.pack(f"<{len(flat)}I", *flat))


def verify_case(arm, summary, archive, package):
    manifest = archive.read(f"manifest-{arm}.json")
    plan = json.loads(manifest)
    term = json.loads((package / "terminal.json").read_bytes())
    if term["plan_sha256"] != sha(manifest) or term["package_id"] != plan["package_id"]:
        raise RuntimeError("A terminal did not bind the frozen manifest")
    summary.update(status=term["status"], reason=term.get("reason"),
                   missing=term["missing"], timeouts=term.get("timeouts", []))
    if not term["receipts"]:
        return
    case_raw = (package / "case-00000.json").read_bytes()
    if term["receipts"] != [sha(case_raw)]:
        raise RuntimeError("A receipt SHA mismatch")
    case = json.loads(case_raw)
    row = case["row"]
    req = plan["tasks"][0]
    if (case["plan_sha256"] != sha(manifest) or row["input_sha256"] != req["input_sha256"]
            or row["case_id"] != req["case_id"]):
        raise RuntimeError("A case did not bind the frozen manifest")
    summary.update(case_sha256=sha(case_raw), stop=row["stop"], wall_s=row["wall_s"])
    if "output_ids" not in row:
        return
    emitted = row["output_ids"]
    matches = emitted["batched"] == emitted["sequential"]
    if matches != row["token_match"] or output_sha(emitted["batched"]) != row["output_token_sha256"]:
        raise RuntimeError("A generated token binding mismatch")
    count = len(req["prefixes"])
    steps = req["steps"]
    if not all(len(ids) == steps + 1 for seqs in emitted.values() for ids in seqs):
        raise RuntimeError("A fixed decode length changed")
    trials = []
    offset = 0
    for name in req["order"]:
        size = count if name == "sequential" else 1
        segment = row["metrics"][offset:offset + size]
        if len(segment) != size or any(info["arm"] != name for info in segment):
            raise RuntimeError("A ABBA slot or batch shape changed")
        times = sum(info["decode_s"] for info in segment)
        headline = {
            "arm": name, "effective_tps": steps * count / times, "decode_s": times,
            "ttft_s": [info["ttft_s"] for info in segment],
            "p50_device_step_ms": [info["p50_device_step_ms"] for info in segment],
            "p95_device_step_ms": [info["p95_device_step_ms"] for info in segment],
            "peak_allocated_bytes": max(info["after"]["peak_allocated"] for info in segment),
            "peak_reserved_bytes": max(info["after"]["peak_reserved"] for info in segment),
        }
        energy = [info["gpu_sample"]["energy_j"] for info in segment]
        headline["energy_j_including_prefill"] = (
            None if any(value is None for value in energy) else sum(energy)
        )
        trials.append(headline)
        offset += size
    if offset != len(row["metrics"]):
        raise RuntimeError("A recorded unassigned ABBA samples")
    summary.update(
        batch=count, context=req["context"], decode_steps=steps, token_match=matches,
        trials=trials, profile_instrumented=req["profile"],
    )
    if req["profile"]:
        events = next(info for info in row["metrics"] if info["profile_instrumented"])
        for key in ("self_device_time_total", "self_cpu_time_total"):
            summary[key] = events[key][:12]
    else:
        rates = {arm: [trial["effective_tps"] for trial in trials if trial["arm"] == arm]
                 for arm in ("batched", "sequential")}
        summary["geometric_mean_tps"] = {arm: statistics.geometric_mean(xs) for arm, xs in rates.items()}
        summary["geometric_speed_ratio"] = (
            summary["geometric_mean_tps"]["batched"] / summary["geometric_mean_tps"]["sequential"]
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("mirror", type=Path)
    args = parser.parse_args()
    res = {"id": args.archive.stem, "arms": {}}
    with zipfile.ZipFile(args.archive) as archive:
        for arm in ("profile", "b1", "b2", "b4", "b8"):
            package = args.mirror / arm
            if (package / "terminal.json").exists():
                result = res["arms"][arm] = {}
                verify_case(arm, result, archive, package)
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

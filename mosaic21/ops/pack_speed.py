"""Package the verified RUN-03 raw measurements and external telemetry."""
import argparse
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import statistics

from check_speed import check
from speed_telemetry import summarize


EVENTS = {"loaded", "assembly", "warmup", "speed_row", "real_generation", "done"}


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def pack_telemetry(queue, destination):
    sources = sorted(queue.glob("telemetry-*.jsonl"))
    metadata = []
    with destination.open("wb") as stream, gzip.GzipFile(
            filename="", fileobj=stream, mode="wb", mtime=0) as compressed:
        for path in sources:
            digest = hashlib.sha256()
            with path.open("rb") as source:
                for chunk in iter(lambda: source.read(1024 * 1024), b""):
                    digest.update(chunk)
                    compressed.write(chunk)
            metadata.append(dict(name=path.name, bytes=path.stat().st_size,
                                 sha256=digest.hexdigest()))
    return dict(sources=metadata, compressed_bytes=destination.stat().st_size,
                compressed_sha256=hashlib.sha256(destination.read_bytes()).hexdigest())


def package(snapshot, plan_path, output):
    integrity = check(snapshot, plan_path, allow_partial=False)
    phase_telemetry = summarize(snapshot)
    plan = json.loads(plan_path.read_bytes())
    queue = snapshot / "queue" / "run03-speed"
    output.mkdir(parents=True, exist_ok=True)
    records, slot_receipts = [], []
    fixed = defaultdict(list)
    eos = defaultdict(list)
    for slot in integrity["slots"]:
        job = slot["job"]
        receipt = json.loads((queue/job/"receipt.json").read_bytes())
        [log] = list((snapshot/receipt["attempt"]/"output").glob("events-*.jsonl"))
        slot_receipts.append(dict(job=job, **receipt))
        for line in log.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            tag = row["event"]
            if tag not in EVENTS:
                continue
            records.append(dict(job=job, **row))
            if tag == "speed_row":
                prefix = row["prefix"]
                fixed[prefix["arm"], prefix["context"]].append(row["metrics"])
            if tag == "real_generation":
                prefix = row["prefix"]
                eos[prefix["arm"], prefix["context"]].append(row["metrics"])

    paths = {
        "integrity": output/"integrity.json",
        "prefixes": output/"prefix-sha.json",
        "telemetry": output/"phase-telemetry.json",
        "events": output/"paired-events.jsonl",
        "receipts": output/"slot-receipts.json",
    }
    write_json(paths["integrity"], integrity)
    write_json(paths["prefixes"], dict(plan_sha256=integrity["plan_sha256"],
               per_prefix=[{k:v for k,v in row.items() if k != "tokens"} for row in plan["per_prefix"]]))
    write_json(paths["telemetry"], phase_telemetry)
    write_json(paths["receipts"], slot_receipts)
    with paths["events"].open("w", encoding="utf-8", newline="\n") as stream:
        for row in records:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",",":"))+"\n")

    telemetry_payload = pack_telemetry(queue, output/"pid-telemetry.jsonl.gz")
    statistics_by_arm = {}
    for (arm, length), rows in sorted(fixed.items()):
        real = eos[arm, length]
        if len(rows) != len(real) or len(rows) != 6:
            raise ValueError(f"expected pair of slots per source for {arm} at {length}")
        diagnostics = statistics_by_arm.setdefault(arm, {})
        diagnostics[length] = dict(
            samples=len(rows),
            median_ttft_s=statistics.median(r["ttft_s"] for r in rows),
            median_prefill_s=statistics.median(r["prefill_s"] for r in rows),
            median_decode_tps=statistics.median(r["decode_tps"] for r in rows),
            median_p50_step_ms=statistics.median(r["p50_step_ms"] for r in rows),
            median_p95_step_ms=statistics.median(r["p95_step_ms"] for r in rows),
            real_eos_count=sum(r["stop"]=="eos" for r in real),
            real_token_limit_count=sum(r["stop"]=="token_limit" for r in real),
        )
    write_json(output/"summary.json", dict(
        contexts=statistics_by_arm, slot_count=len(slot_receipts),
        job_seconds=sum(r["seconds"] for r in slot_receipts),
        payload_sha256={key:hashlib.sha256(path.read_bytes()).hexdigest() for key,path in paths.items()},
        telemetry=telemetry_payload,
        snapshot=json.loads((snapshot/"snapshot-metadata.json").read_bytes()),
        comparison="descriptive median by arm; use whole-prefix paired estimates for inference",
    ))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("snapshot", type=Path)
    cli.add_argument("plan", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    package(args.snapshot, args.plan, args.output)

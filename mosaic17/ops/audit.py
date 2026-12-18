"""Reconstruct process envelopes and train throughput from the immutable raw logs."""
import csv
import datetime
import json
import pathlib
import sys

root = pathlib.Path(__file__).resolve().parents[1] / "runs"


def utc(timestamp):
    return datetime.datetime.fromtimestamp(timestamp, datetime.timezone.utc).isoformat(timespec="milliseconds")


def summary(events):
    active = None
    previous = None
    for e in events:
        if "start" in e:
            assert active is None, "worker overlap"
            active = e
            pid = None
            low = e["free"]
        if "active" in e:
            assert active and e["active"] == active["start"]["id"]
            pid = e["pid"]
            low = min(low, e["free"])
        if "end" not in e:
            continue
        name = e["end"]
        assert active and name == active["start"]["id"]
        output = root / name / "result.json"
        r = json.loads(output.read_bytes()) if output.exists() else {}
        if r:
            assert e["code"] == 0
            assert r["tokens"] == 8192 * r["step"]
            assert r["dev"]["tokens"] == sum(doc["tokens"] for doc in r["dev"]["docs"])
        yield dict(run=name, pid=pid, start=utc(active["t"]), end=utc(e["t"]),
                   process_s=round(e["t"]-active["t"], 4),
                   gap_s=round(active["t"]-previous, 4) if previous else "",
                   min_free_gib=round(min(low,e["free"]), 5), exit_code=e["code"],
                   steps=r.get("step",""), targets=r.get("tokens",""),
                   trainer_s=r.get("seconds",""), dev_ppl=r.get("dev",{}).get("ppl",""))
        active = None
        previous = e["t"]


if __name__ == "__main__":
    rows = list(summary(map(json.loads, (root / "worker.jsonl").read_text().splitlines())))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

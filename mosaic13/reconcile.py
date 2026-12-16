"""Reconcile the pre-log_bytes narrow_43 run on a local copy of the SSH archive."""
import json
from pathlib import Path


def reconcile(root):
    log = root / "runs/narrow_43/metrics.jsonl"
    rows = log.read_bytes().splitlines(keepends=True)
    events = [json.loads(line) for line in rows]
    i, = [k for k, e in enumerate(events) if e["event"] == "resume"]
    assert events[i]["step"] == 512
    old = (root / "interrupt_narrow43.jsonl").read_bytes().splitlines(keepends=True)
    assert [json.loads(r)["step"] for r in old[-2:]] == [640, 768]
    assert rows[:len(old)-2] == old[:-2]
    if events[i-1]["step"] > 512:
        assert rows[:i] == old
        rows = rows[:i-2] + rows[i:]
        i -= 2
    assert rows[:i] == old[:-2]
    saved, resumed = (json.loads(r) for r in rows[i-1:i+1])
    assert saved["event"] == "dev"
    assert all(saved[k] == resumed[k] for k in ("tokens", "train_s", "step"))
    assert events[0]["config"] == resumed["config"]
    assert events[0]["data_sha256"] == resumed["data_sha256"]
    total = sum(r["n_tokens"] for r in map(json.loads, rows) if r["event"] == "train")
    assert total == events[-1]["tokens"] == 33554432
    if log.read_bytes() != b"".join(rows):
        log.write_bytes(b"".join(rows))


if __name__ == "__main__":
    reconcile(Path(__file__).parent / "raw")

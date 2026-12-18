"""Keep diagnostic stdout and failed jobs, avoiding duplicate train progress."""
import json
from pathlib import Path

root = Path("mosaic18/runs")
for raw in (root / "worker.jsonl").read_text().splitlines():
    try:
        record = json.loads(raw)
    except json.JSONDecodeError:
        # A concurrent heartbeat can be truncated until the next snapshot.
        continue
    if "end" not in record:
        continue
    name = record["end"]
    src = Path("scratch/logs", name+".log")
    if name.startswith("dr_") or not (root / name / "result.json").exists() or record["code"]:
        dst = root / "stdout" / (name+".txt")
        dst.parent.mkdir(exist_ok=True)
        dst.write_bytes(src.read_bytes())

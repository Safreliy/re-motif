"""Cross-check stage chronology and report wall time separately for training and archive replay."""
import hashlib
import json
from pathlib import Path
from queue_stages import ORDER, describe, digest

ROOT = Path(__file__).resolve().parent / "runs"


def read(path):
    return json.loads(path.read_bytes())


def elapsed(name, previous):
    marker = read(ROOT / (name + ".done"))
    path = ROOT / (name + ".plan")
    assert marker["code"] == 0 and marker["start"] >= previous, name
    assert marker["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest(), name
    return read(path), marker["start"], marker["end"]


def summarize():
    expected = describe()
    assert expected == read(ROOT / "stages.json")
    blocks = {}
    previous = 0
    for stage in ORDER:
        rows = []
        seconds = 0.
        for b in range(5):
            name = f"t{stage}{b}"
            plan, start, previous = elapsed(name, previous)
            if b == 0:
                first = start
            seconds += previous - start
            assert digest(plan["jobs"]) == expected[name]["sha256"]
            for job in plan["jobs"]:
                row = read(ROOT / name / (job["id"] + ".json"))
                assert row["id"] == job["id"]
                rows.append(row)
        blocks[stage] = dict(start=first, end=previous, wall_s=seconds,
                             rows=len(rows), vectors=sum(r["n"] for r in rows),
                             fit_s=sum(r["fit_s"] for r in rows),
                             inference_s=sum(r["inference_s"] for r in rows))
    assert sum(b["rows"] for b in blocks.values()) == 4290
    previous = blocks["100b"]["end"]
    replays = {}
    for i, stage in enumerate(("100m","100v","020m","500m","000m","020v","500v","000v")):
        if i == 2:
            assert previous <= blocks["020m"]["start"]
            previous = blocks["000b"]["end"]
        name = f"replay{i}"
        plan, start, previous = elapsed(name, previous)
        assert plan["plans"] == [f"t{stage}{b}" for b in range(5)]
        models = []
        for block in plan["plans"]:
            report = read(ROOT / name / (block + ".json"))
            assert {r["raw"] for r in report["models"]} == {p.name for p in (ROOT / block).glob("*.json")}
            for m in report["models"]:
                original = read(ROOT / block / m["raw"])
                assert m["n"] == original["n"]
            models.extend(report["models"])
        assert len(models) == blocks[stage]["rows"]
        replays[name] = dict(stage=stage, wall_s=previous-start, start=start, end=previous,
                             models=len(models), exact=sum(m["exact"] for m in models),
                             vectors=sum(m["n"] for m in models),
                             changed=sum(m["changed"] for m in models),
                             max_abs=max(m["max_abs"] for m in models))
    return dict(test=blocks, replay=replays)


if __name__ == "__main__":
    print(json.dumps(summarize(), indent=2))

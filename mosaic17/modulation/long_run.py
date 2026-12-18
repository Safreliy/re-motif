"""Rebuild descriptive long-horizon contrasts for the pilot winner."""
import json
import statistics
import sys
from pathlib import Path
from .pairs import summarize


def measure(root):
    target = root / "b_tilecall_long"
    runs = [root / name for name in ("n1a", "m1", "matrix_long")] + [target]
    records = [json.loads((path / "result.json").read_text()) for path in runs]
    names = [r["variant"] for r in records]
    if names != ["narrow", "bank:matrix_gate", "bank:matrix", "modulation:b_tilecall"]:
        raise ValueError(names)
    results = list(summarize(runs, [(name, names[-1]) for name in names[:-1]]))
    for row, ref in zip(results, records):
        row["train_seconds_pct"] = 100 * (records[-1]["seconds"]/ref["seconds"] - 1)
    probe = json.loads((target / "probe.json").read_text())
    return dict(seed=records[-1]["seed"], steps=records[-1]["step"],
                dev_ppl=records[-1]["dev"]["ppl"], seconds=records[-1]["seconds"],
                saturation=statistics.mean(r["saturation"] for r in probe),
                contrasts=results)


if __name__ == "__main__":
    print(json.dumps(measure(Path(sys.argv[1])), allow_nan=False, indent=2))

"""Summarize matched nested-call interventions; each support row gets equal weight."""
import argparse
import json
from collections import defaultdict
from statistics import mean


def summary(lines):
    groups = defaultdict(dict)
    for raw in lines:
        row = json.loads(raw)
        key = row["method"], row["bank"], row["task"], row["support"]
        assert row["condition"] not in groups[key]
        groups[key][row["condition"]] = row
    table = defaultdict(list)
    for (method, bank, _, _), rows in groups.items():
        original, nested, weak = (rows[k] for k in ("base", "nested", "weak"))
        assert nested["edits"] == weak["edits"]
        assert original["changed"] == 0
        n = original["n"]
        measurements = dict(acc=100 * original["correct"] / n,
                            bypass_acc=100 * nested["correct"] / n,
                            weak_acc=100 * weak["correct"] / n,
                            edits=nested["edits"], pct_slots=100 * nested["edits"] / nested["slots"],
                            pct_changed=100 * nested["changed"] / n,
                            pct_changed_weak=100 * weak["changed_vs_bypass"] / n,
                            rms=nested["rms"], rms_weak=weak["rms_vs_bypass"],
                            rms_per_100=nested["rms_per_100"], weak_per_100=weak["weak_per_100"])
        table[method, str(bank)].append(measurements)
        table[method, "all"].append(measurements)
    for (method, bank), rows in sorted(table.items()):
        average = {k: [row[k] for row in rows if row[k] is not None] for k in rows[0]}
        yield dict(method=method, bank=bank, n=len(rows), active=len(average["rms_per_100"]),
                   **{k: round(mean(v), 7) if v else None for k, v in average.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("damage", type=argparse.FileType("r"))
    for summary_row in summary(parser.parse_args().damage):
        print(json.dumps(summary_row, allow_nan=False))

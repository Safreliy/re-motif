"""Aggregate only within one support size, topology and domain.

Count a component once per bank, regardless of its number of output ports.
Nested calls are references in the decomposition, not additional route slots.
"""
import json
from pathlib import Path
import sys


def summarize(rows):
    k, = {r["k"] for r in rows}
    assert all(r["split"] == "test" and r["source_match"] for r in rows)
    result = []
    for method in ("frequency", "local_frequency"):
        banks = sorted((r for r in rows if r["method"] == method), key=lambda r:r["seed"])
        assert len({r["signature"] for r in banks}) == len(banks) == 5
        assert [r["seed"] for r in banks] == list(range(5))
        for dataset, tasks in (("c100", [f"c{i}" for i in range(12, 20)]), ("c10", ["c10all"])):
            if k == 500 and dataset == "c100":
                continue
            per_task = 1 if k == 0 else 3
            calls = []
            for bank in banks:
                assert set(tasks) <= set(bank["tasks"])
                for c in bank["components"]:
                    part = [c["by_task"][s] for s in tasks]
                    assert all(r["maps"] == per_task for r in part)
                    calls.append(dict(seed=bank["seed"], type_id=c["type_id"], generation=c["generation"],
                        tasks=sum(r["direct"] + r["nested"] > 0 for r in part),
                        used_maps=sum(c["tasks"].get(s, 0) for s in tasks),
                        direct=sum(r["direct"] for r in part), nested=sum(r["nested"] for r in part),
                        fine=sum(r["grid"].get("16", 0) for r in part),
                        coarse=sum(r["grid"].get("8", 0) for r in part)))
            n = len(banks) * len(tasks) * per_task
            out = dict(k=k, dataset=dataset, method=method, maps=n, slots=n * 1536, types=len(calls),
                       all_tasks=sum(r["tasks"] == len(tasks) for r in calls),
                       all_maps=sum(r["used_maps"] == len(tasks) * per_task for r in calls),
                       two_grids=sum(bool(r["fine"] and r["coarse"]) for r in calls),
                       nested_types=sum(r["nested"] > 0 for r in calls),
                       missing=[(r["seed"],r["type_id"]) for r in calls if not r["tasks"]])
            for key in ("direct", "nested", "fine", "coarse"):
                out[key] = sum(r[key] for r in calls)
            out["gen2_direct"] = sum(r["direct"] for r in calls if r["generation"] == 2)
            assert out["fine"] + out["coarse"] == out["direct"] + out["nested"]
            result.append(out)
    return result


if __name__ == "__main__":
    print(json.dumps(summarize(json.loads(Path(sys.argv[1]).read_bytes())), indent=2))

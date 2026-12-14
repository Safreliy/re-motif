"""Descriptive per-arm selection and retention from growth_lineage.py output."""
import json
from pathlib import Path
import sys


def lifetime(rows):
    summary = {}
    for spatial in (True, False):
        for growth in (False, True):
            banks = [b for b in rows if b["spatial"] == spatial and b["growth"] == growth]
            seeds = sorted(b["seed"] for b in banks)
            assert len(set(seeds)) == len(banks) and banks
            arm = ("spatial_" if spatial else "local_") + ("growth" if growth else "static")
            result = summary[arm] = dict(seeds=seeds)
            for gen in (1, 2):
                logs = [b["rounds"][gen - 1] for b in banks]
                outcomes = {k:sum(r["decision"].get(k, 0) for r in logs)
                            for k in ("accepted", "no_loss_gain", "price", "beaten")}
                assert sum(outcomes.values()) == len(seeds) * 12
                result[f"round{gen}"] = dict(action=logs[0]["action"], **outcomes,
                    unique_within_stages=sum(r["unique_within_stages"] for r in logs),
                    rounds_changed_by_price=sum(r["selected"] != r["unpenalized_given_same_history"]
                                                for r in logs))
                proposals = sum(r["proposed_types"].get(str(gen), 0)
                                for b in banks for r in b["rounds"])
                types = [(b["seed"], t) for b in banks for t in b["components"] if t["generation"] == gen]
                counts = dict(proposed=proposals, accepted=len(types),
                              absent_in=sorted(set(seeds) - {seed for seed, _ in types}) if growth else [])
                if not growth:
                    assert not proposals and not types
                    continue
                for stage in ("after_200", "after_400", "source", "prior"):
                    active = [(seed, t["kind"], t[stage]) for seed, t in types if t[stage] is not None]
                    counts[stage] = dict(exist=len(active),
                        used=sum(bool(c["direct"] or c["nested"]) for _, _, c in active),
                        unused=[[s, k] for s,k,c in active if not c["direct"] and not c["nested"]],
                        direct_calls=sum(c["direct"] for _, _, c in active),
                        nested_calls=sum(c["nested"] for _, _, c in active))
                result[f"generation{gen}"] = counts
    return summary


if __name__ == "__main__":
    print(json.dumps(lifetime(json.loads(Path(sys.argv[1]).read_bytes())), indent=2))

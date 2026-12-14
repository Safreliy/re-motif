"""Replay source selection from logged losses and check the resulting programs.

No images or labels. Audits the selected frequency factory and the matched
static route edits. Losses are inputs, not independently estimated here.
"""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import torch

from growth_audit import _port_info, summarize
from model import BASE, Mosaic


def check_proposal(row, defs, generation, first_ports, grow):
    # Count the unpadded description charged to the search, not a file length.
    extra = row["defs"]
    assert row["bits"] == sum(1 + 88 * len(comp) for comp in extra)
    assert all(0 <= row[k] < BASE for k in ("from_port", "linked_port"))
    assert row["from_port"] != row["linked_port"]
    if not grow:
        assert not extra and row["start"] == row["linked_port"]
        return
    joint = generation == 2 and not first_ports
    assert len(extra) == 1 + int(joint)
    assert len(extra[-1]) == 1 + (row["index"] // 2) % 2
    first = BASE + sum(map(len, defs))
    assert row["start"] == first + int(joint)
    # In round two a surviving first-generation port is used, or the
    # proposal must pay for and supply a complete first-generation child.
    child = row["linked_port"]
    if joint:
        child = first
        assert len(extra[0]) == 1
    elif generation == 2:
        child = first_ports[(row["index"] // 2) % len(first_ports)]
    for output in extra[-1]:
        assert output[0] == [row["from_port"], list(range(9)), 1.]
        assert output[1][0] == child
    for comp in extra:
        for output in comp:
            assert len(output) == 2
            for ref, wire, gain in output:
                assert 0 <= ref < first and len(wire) == 9 and min(wire) >= 0 and max(wire) <= 8
                assert gain in (1., .5, -.5, .25, -.25)
        first += len(comp)
    assert all(d == generation for _, d, _ in _port_info(defs + extra)[row["start"]:])


def calls_at_selection(log):
    # Propagate multiplicities back through a topologically ordered port DAG.
    # Only the histogram was logged at selection, so no grid is inferred here.
    ports = _port_info(log["definitions"])
    nested = [0] * len(ports)
    types = {}
    for p in range(len(ports) - 1, BASE - 1, -1):
        kind, depth, children = ports[p]
        direct = log["uses"][p]
        entry = types.setdefault(kind, dict(direct=0, nested=0))
        entry["direct"] += direct
        entry["nested"] += nested[p]
        for child in children:
            nested[child] += direct + nested[p]
    return types


def audit(path):
    job = json.loads(path.read_bytes())
    assert job["method"] == "source" and job["grow"] == [200, 400]
    assert job["steps"] == 3000 and job["width"] == 64 and job["pyramid"]
    assert len(job["lineage"]) == 2
    pt = path.with_suffix(".pt")
    assert hashlib.sha256(pt.read_bytes()).hexdigest() == job["pt_sha"]
    ck = torch.load(pt, map_location="cpu", weights_only=True)
    m = Mosaic(**ck["config"]).set_map(ck["hard"])
    m.load_state_dict(ck["state"])
    assert ck["hard"] == m.hard_map()
    assert m.growth == job["growth"] and m.spatial == job["spatial"]
    assert hashlib.sha256(json.dumps(m.hard_map(), sort_keys=True).encode()).hexdigest() == job["map_sha"]
    assert m.tasks == 10
    result = dict(id=job["id"], seed=job["bank"], spatial=m.spatial, growth=m.growth, rounds=[])
    defs = []
    for gen, log in enumerate(job["lineage"], 1):
        assert gen == log["generation"] and log["mode"] == "frequency" and log["price"] == 1e-6
        assert log["growth"] == m.growth and log["cuda_rng"][0] == log["cuda_rng"][1]
        assert len(log["removals"]) == 16
        for k, row in enumerate(log["removals"]):
            assert row["port"] == k and row["substitute"] != k
            assert row["delta"] == row["ce"] - log["before"]["ce"]
        first_ports = list(range(BASE, BASE + sum(map(len, defs))))
        assert first_ports == log["gen1_available"]
        trials = log["trials"]
        assert len(trials) == 12
        previous = log["before"]
        selected = []
        counts = Counter()
        decisions = []
        unique_edits = 0
        unpenalized = []
        rewires = []
        proposed_types = Counter()
        accepted_types = Counter()
        for stage in range(3):
            rows = trials[stage * 4:stage * 4 + 4]
            for index, r in enumerate(rows, stage * 4):
                assert (r["stage"], r["index"]) == (stage, index)
                check_proposal(r, defs, gen, first_ports, m.growth)
                assert r["previous"] == previous
                assert r["gain"] == previous["ce"] - r["ce"] - 1e-6 * r["bits"]
            # Same stage, same starting state. Sign mutation only changes compounds.
            edits = {}
            for r in rows:
                key = (r["from_port"], r["start"], r["index"] % 4 >= 2,
                       json.dumps(r["defs"]))
                outcome = (r["ce"], r["acc"], r["replacements"])
                assert edits.setdefault(key, outcome) == outcome
            unique_edits += len(edits)
            plain = min(rows, key=lambda r: r["ce"])
            if plain["ce"] < previous["ce"]:
                unpenalized.append(plain["index"])
            top = max(rows, key=lambda r: r["gain"])
            for r in rows:
                won = r is top and r["gain"] > 0
                assert r["accepted"] == won
                reason = ("accepted" if won else "beaten" if r["gain"] > 0 else
                          "price" if r["ce"] < previous["ce"] else "no_loss_gain")
                counts[reason] += 1
                decisions.append(reason)
                if r["defs"]:
                    proposed_types[gen] += 1
                    if won:
                        accepted_types[gen] += 1
                    if len(r["defs"]) == 2:
                        # One joint submission includes a fresh first-generation type.
                        proposed_types[1] += 1
                        if won:
                            accepted_types[1] += 1
            if top["gain"] > 0:
                selected.append(top["index"])
                if not m.growth:
                    rewires.append({k:top[k] for k in ("index", "from_port", "start", "replacements")})
                defs.extend(top["defs"])
                previous = {k:top[k] for k in ("ce", "acc")}
        assert log["accepted"] == selected and log["after"] == previous and log["definitions"] == defs
        assert len(log["uses"]) == len(_port_info(defs)) and sum(log["uses"]) == m.routes[..., 0].numel()
        result["rounds"].append(dict(generation=gen, selected=selected, decision=counts,
                                     unique_within_stages=unique_edits,
                                     unpenalized_given_same_history=unpenalized,
                                     rewires=rewires, action="grow" if m.growth else "rewire",
                                     proposed_types=proposed_types, accepted_types=accepted_types,
                                     decisions=decisions, deployments=log["uses"][BASE:]))
    assert m.defs == defs
    final = summarize(m.hard_map())
    prior = summarize(m.transfer(5).hard_map())
    result.update(disagreement=final["disagreement"], unique_maps=final["unique_maps"],
                  source_slots=final["calls_per_map"] * m.tasks, prior_slots=prior["calls_per_map"])
    first, second = (calls_at_selection(log) for log in job["lineage"])
    components = []
    for kind in range(BASE, BASE + len(defs)):
        generation = max(d for t, d, _ in _port_info(defs) if t == kind)
        entry = dict(kind=kind, generation=generation, outputs=len(defs[kind - BASE]))
        entry.update(after_200=first.get(kind), after_400=second[kind])
        for name, summary in (("source", final), ("prior", prior)):
            stat = summary["types"].get(kind, {})
            entry[name] = {k:stat.get(k, 0) for k in ("direct", "nested")}
            entry[name]["tasks"] = len(stat.get("task_calls", {}))
            entry[name]["grids"] = stat.get("grids", {})
        components.append(entry)
    result["components"] = components
    for gen in [1, 2]:
        assert sum(r["accepted_types"][gen] for r in result["rounds"]) == sum(
            c["generation"] == gen for c in components)
    return result


if __name__ == "__main__":
    torch.set_num_threads(1)
    files = [f for root in sys.argv[1:] for f in sorted(Path(root).glob("s_*.json"))]
    assert files
    print(json.dumps([audit(p) for p in files], indent=2, allow_nan=False))

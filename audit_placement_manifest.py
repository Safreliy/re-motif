"""Audit executable placement separation from a Level I split manifest."""

import argparse
from collections import defaultdict
from itertools import permutations, product
import json
from pathlib import Path


def graph_signature(graph):
    """Canonicalize phase-labeled edges, ignoring slots, banks, delays and readout order."""
    roles = defaultdict(list)
    reads = defaultdict(list)
    roots = defaultdict(list)
    for occurrence, phase in graph["readouts"]:
        reads[occurrence].append(phase)
    for edge in graph["edges"]:
        if edge["src_occ"] == -1:
            roots[edge["dst_occ"]].append(edge["dst_phase"])
    for occurrence in graph["occurrences"]:
        identifier = occurrence["occ_id"]
        roles[tuple(sorted(roots[identifier])), tuple(sorted(reads[identifier]))].append(identifier)
    groups = [roles[role] for role in sorted(roles)]
    readouts = graph["readouts"]
    edges = graph["edges"]
    canonical = None
    for ordering in product(*(permutations(group) for group in groups)):
        labels = {old: new for new, old in enumerate(item for group in ordering for item in group)}
        labels[-1] = -1
        wiring = tuple(sorted(
            (labels[e["src_occ"]], e["src_phase"], labels[e["dst_occ"]], e["dst_phase"], e["kind"])
            for e in edges
        ))
        candidate = wiring, tuple(sorted((labels[r], phase) for r, phase in readouts))
        if canonical is None or candidate < canonical:
            canonical = candidate
    return canonical


def audit(manifest):
    split_by_name = {
        name: split for split, names in manifest["placement_splits"].items() for name in names
    }
    result = {}
    for branch in ("placements", "closed_placements"):
        grouped = defaultdict(list)
        for graph in manifest["placement_manifest"][branch]:
            grouped[graph_signature(graph)].append(graph["name"])
        expected = [name + ("_closed" if branch == "closed_placements" else "") for name in split_by_name]
        if sorted(expected) != sorted(name for names in grouped.values() for name in names):
            raise ValueError(f"Placement inventory does not match declared splits for {branch}")
        result[branch] = {
            "canonical_graphs": len(grouped),
            "cross_split_collisions": [
                names for names in grouped.values()
                if len({split_by_name[name.removesuffix("_closed")] for name in names}) > 1
            ],
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    result = audit(json.loads(args.manifest.read_text(encoding="utf-8")))
    print(json.dumps(result, indent=2))
    if any(branch["cross_split_collisions"] for branch in result.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()

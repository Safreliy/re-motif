from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any

ENCODER = (-1, 0)


@dataclass(frozen=True)
class Occurrence:
    occ_id: int
    type_id: int
    start: int
    slot: int
    width_m: int = 32
    q: int = 3

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Edge:
    src_occ: int
    src_phase: int
    dst_occ: int
    dst_phase: int
    kind: str = "msg"  # msg | encoder | readout

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PlacementSpec:
    name: str
    family: str
    occurrences: list[Occurrence]
    edges: list[Edge]
    readouts: list[tuple[int, int]]
    metadata: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "family": self.family,
            "occurrences": [o.to_dict() for o in self.occurrences],
            "edges": [e.to_dict() for e in self.edges],
            "readouts": [[int(r), int(t)] for r, t in self.readouts],
            "metadata": self.metadata,
        }

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "PlacementSpec":
        return PlacementSpec(
            name=d["name"],
            family=d["family"],
            occurrences=[Occurrence(**o) for o in d["occurrences"]],
            edges=[Edge(**e) for e in d["edges"]],
            readouts=[(int(a), int(b)) for a, b in d["readouts"]],
            metadata=dict(d.get("metadata", {})),
        )

    def to_model_placement(self, *, closed: bool = False, q: int = 3):
        # Convert to codex-1 model contract shape.
        # Model expects: occurrences tuple[Occurrence(type_id,start,slot,phase_types=None)],
        # incoming dict[(r,t), tuple[(r,t),...]], readouts tuple[(r,t),...].
        from types import SimpleNamespace

        occs = tuple(SimpleNamespace(type_id=o.type_id, start=o.start, slot=o.slot, phase_types=None) for o in self.occurrences)
        incoming: dict[tuple[int, int], tuple[tuple[int, int], ...]] = {}
        # encoder edges
        for e in self.edges:
            if e.kind == "encoder":
                incoming.setdefault((e.dst_occ, e.dst_phase), tuple())
                incoming[(e.dst_occ, e.dst_phase)] = incoming[(e.dst_occ, e.dst_phase)] + (ENCODER,)
        # inter-occurrence/message edges
        for e in self.edges:
            if e.kind == "msg":
                key = (e.dst_occ, e.dst_phase)
                incoming.setdefault(key, tuple())
                incoming[key] = incoming[key] + ((e.src_occ, e.src_phase),)
        # closed mode: ensure explicit phase-last->phase0 routes for sequential rows/paths exist in manifest;
        # if absent and closed requested, add chain by start then slot.
        if closed:
            # Add missing chain links by occurrence order as conservative fallback.
            by_order = sorted(range(len(self.occurrences)), key=lambda i: (self.occurrences[i].start, self.occurrences[i].slot, i))
            for a, b in zip(by_order, by_order[1:]):
                key = (b, 0)
                src = (a, q - 1)
                incoming.setdefault(key, tuple())
                if src not in incoming[key]:
                    incoming[key] = incoming[key] + (src,)
                # in closed mode drop non-endpoint encoder/readout-like msg? keep explicit routes only;
                # caller should provide closed manifests. We only ensure reachability.
        readouts = tuple((int(r), int(t)) for r, t in self.readouts)
        return SimpleNamespace(occurrences=occs, incoming=incoming, readouts=readouts, name=self.name)


def _base_occurrences(rows: int, cols: int, q: int = 3, m: int = 32, start_offset: int = 0, staggered: bool = False, sparse: bool = False):
    occs = []
    occ_id = 0
    for r in range(rows):
        for c in range(cols):
            if sparse and (r == 0 and c == 1):
                continue
            start = start_offset + (1 if (staggered and (c % 2 == 1)) else 0)
            occs.append(Occurrence(occ_id=occ_id, type_id=(occ_id % 8), start=start, slot=r * 10 + c, width_m=m, q=q))
            occ_id += 1
    return occs


def make_placement(name: str, family: str, *, rows: int = 2, cols: int = 4, q: int = 3, m: int = 32,
                   start_offset: int = 0, staggered: bool = False, sparse: bool = False, closed: bool = False) -> PlacementSpec:
    occs = _base_occurrences(rows, cols, q=q, m=m, start_offset=start_offset, staggered=staggered, sparse=sparse)
    edges: list[Edge] = []
    # index by row/col
    grid: dict[tuple[int, int], int] = {}
    for o in occs:
        r = o.slot // 10
        c = o.slot % 10
        grid[(r, c)] = o.occ_id
    # encoder to first-row phase0
    for c in range(cols):
        oid = grid.get((0, c))
        if oid is not None:
            edges.append(Edge(src_occ=-1, src_phase=0, dst_occ=oid, dst_phase=0, kind="encoder"))
    # inter-occurrence open routes: row0 phase2 -> row1 phase0 for same/adjacent col
    if not closed:
        for c in range(cols):
            src = grid.get((0, c))
            dst = grid.get((1, c))
            if src is not None and dst is not None:
                edges.append(Edge(src_occ=src, src_phase=q - 1, dst_occ=dst, dst_phase=0, kind="msg"))
            # small lateral open route
            dst2 = grid.get((1, min(cols - 1, c + 1)))
            if src is not None and dst2 is not None and dst2 != dst:
                edges.append(Edge(src_occ=src, src_phase=q - 2, dst_occ=dst2, dst_phase=0, kind="msg"))
    else:
        # closed: explicit phase-last -> phase0 sequential routes through rows (row-wise chain)
        # connect row0 col c to row1 col c; also chain columns within row for reachability when sparse
        for c in range(cols):
            src = grid.get((0, c))
            dst = grid.get((1, c))
            if src is not None and dst is not None:
                edges.append(Edge(src_occ=src, src_phase=q - 1, dst_occ=dst, dst_phase=0, kind="msg"))
        # ensure all occurrences are on some path by chaining in row-major order
        ordered = sorted(occs, key=lambda o: (o.start, o.slot, o.occ_id))
        for a, b in zip(ordered, ordered[1:]):
            edges.append(Edge(src_occ=a.occ_id, src_phase=q - 1, dst_occ=b.occ_id, dst_phase=0, kind="msg"))
    # readouts from last row final phase
    readouts = []
    for c in range(cols):
        oid = grid.get((rows - 1, c))
        if oid is not None:
            readouts.append((oid, q - 1))
    # dedupe edges
    seen = set()
    uniq = []
    for e in edges:
        k = (e.src_occ, e.src_phase, e.dst_occ, e.dst_phase, e.kind)
        if k in seen:
            continue
        seen.add(k)
        uniq.append(e)
    return PlacementSpec(
        name=name,
        family=family,
        occurrences=occs,
        edges=uniq,
        readouts=readouts,
        metadata={"rows": rows, "cols": cols, "q": q, "m": m, "closed": closed, "start_offset": start_offset, "staggered": staggered, "sparse": sparse},
    )


def default_placement_manifest(q: int = 3, m: int = 32) -> dict[str, Any]:
    specs = [
        make_placement("grid_2x4_q3_s0", "grid", start_offset=0, q=q, m=m),
        make_placement("grid_2x4_q3_s1", "grid", start_offset=1, q=q, m=m),
        make_placement("staggered_2x4_q3", "staggered", staggered=True, q=q, m=m),
        make_placement("sparse_2x4_q3", "sparse", sparse=True, q=q, m=m),
        make_placement("chain_4_q3", "chain", rows=1, cols=4, q=q, m=m),
    ]
    # closed variants for H2
    closed_specs = [
        make_placement("grid_2x4_q3_s0_closed", "grid_closed", start_offset=0, q=q, m=m, closed=True),
        make_placement("grid_2x4_q3_s1_closed", "grid_closed", start_offset=1, q=q, m=m, closed=True),
    ]
    return {"version": "v1", "q": q, "m": m, "placements": [s.to_dict() for s in specs], "closed_placements": [s.to_dict() for s in closed_specs]}


def load_placement_manifest(d: dict[str, Any]) -> dict[str, PlacementSpec]:
    out = {}
    for s in d.get("placements", []) + d.get("closed_placements", []):
        ps = PlacementSpec.from_dict(s)
        out[ps.name] = ps
    return out

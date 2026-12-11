"""Frozen functional placement families for the held-out Omniglot comparison."""

from collections import Counter
from pathlib import Path
import json
import random


from nsgraph.model import ENCODER, ModelConfig, Occurrence, Placement, SubgraphLibrary

from .models import Compact, HIDDEN, PORT_WIDTH, make_model

MANIFEST = Path(__file__).with_name("omniglot_main.json")


def manifest():
    return json.loads(MANIFEST.read_text())


def staged_placement(graph_id, *, closed=False):
    spec = manifest()["placement_families"]
    family = next(family for family in spec.values() if graph_id in family["ids"])
    rng = random.Random(graph_id)
    chain_sizes = family["chain_sizes"].copy()
    rng.shuffle(chain_sizes)
    order = rng.sample(range(10), 10)
    types = [0, 1, 2, 3, 0, 1, 2, 3, 0, 1]
    different = [types[shift:] + types[:shift] for shift in (1, 3)]
    occurrences = [Occurrence(types[i], 3 * order.index(i), i,
                               (types[i], different[0][i], different[1][i])) for i in range(10)]
    incoming, readouts, edges = {}, [], []
    start = 0
    for size in chain_sizes:
        path = order[start:start + size]
        start += size
        incoming[path[0], 0] = (ENCODER,)
        for source, target in zip(path, path[1:]):
            incoming[target, 0] = ((source, 2),)
            edges.append((source, target))
        readouts.append((path[-1], 2))
    if not closed:
        for index in range(10):
            for phase in (1, 2):
                incoming[index, phase] = (ENCODER,)
        for source, target in rng.sample(edges, 4):
            incoming[target, 1] = ((source, 0),)
    return Placement(tuple(occurrences), incoming, tuple(readouts))


def path_identity(graph):
    """Canonical endpoint wiring under occurrence relabeling and readout permutation."""
    successors = {}
    roots = []
    for (target, phase), (source,) in graph.incoming.items():
        if phase != 0:
            continue
        if source == ENCODER:
            roots.append(target)
        elif source[1] != 2 or source[0] in successors:
            raise ValueError("Expected a disjoint forest of directed endpoint paths")
        else:
            successors[source[0]] = target
    lengths = []
    visited = set()
    sinks = set()
    for root in roots:
        node, length = root, 1
        while node in successors:
            if node in visited:
                raise ValueError("Repeated path node")
            visited.add(node)
            node = successors[node]
            length += 1
        visited.add(node)
        sinks.add((node, 2))
        lengths.append(length)
    if len(visited) != len(graph.occurrences) or sinks != set(graph.readouts):
        raise ValueError("Endpoint paths must reach every occurrence and readout")
    return tuple(sorted(lengths))


def graph_invariants(graph):
    imports = Counter(phase for _, phase in graph.incoming)
    internal_routes = sum(source != ENCODER for sources in graph.incoming.values() for source in sources)
    return {"identity": path_identity(graph), "active_occurrences": len(graph.occurrences),
            "endpoint_depth": max(path_identity(graph)) * 3, "imports_by_phase": dict(imports),
            "readout_count": len(graph.readouts), "internal_routes": internal_routes}


def make_staged_model(variant, input_dim, output_dim):
    if variant == "head":
        return make_model(variant, input_dim, output_dim)
    if variant == "compact":
        return Compact(input_dim, output_dim, adaptable_width=176, hidden_width=17, readout_width=16)
    return SubgraphLibrary(ModelConfig(
        input_dim=input_dim, output_dim=output_dim, num_types=4, num_occurrences=10,
        q=3, m=HIDDEN, p=PORT_WIDTH, max_fanin=1, num_readouts=4,
        sharing="coherent" if variant == "closed" else variant,
        ports="closed" if variant == "closed" else "open",
    ))

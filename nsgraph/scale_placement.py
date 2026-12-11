"""Balanced placements for scaling the coherent open subgraph library."""

from random import Random

from nsgraph.model import ENCODER, ModelConfig, Occurrence, Placement


def make_scale_placement(
    config: ModelConfig, *, columns: int, seed: int = 0, index: int = 0
) -> Placement:
    """Build a layered graph with every stage on an encoder-to-readout path.

    A seeded permutation of the bank supplies successive blocks of IDs. Each
    placement uses the bank as evenly as possible, including when the bank is
    wider than the placement. Shuffling within each block varies type order.
    """
    if config.sharing != "coherent" or config.ports != "open":
        raise ValueError("scale placements require coherent sharing and open ports")
    if columns < 1 or config.num_occurrences % columns or config.num_readouts != columns:
        raise ValueError("columns must divide num_occurrences and equal num_readouts")
    if index < 0:
        raise ValueError("placement index must be nonnegative")

    rows = config.num_occurrences // columns
    if rows > 1 and columns > 1 and config.max_fanin < 2:
        raise ValueError("multicolumn routes require max_fanin >= 2")
    bank = list(range(config.num_types))
    Random(seed).shuffle(bank)
    offset = index * config.num_occurrences
    types = [bank[(offset + r) % len(bank)] for r in range(config.num_occurrences)]
    Random(f"{seed}:{index}").shuffle(types)

    last_phase = config.q - 1
    occurrences = []
    incoming = {}
    for row in range(rows):
        for column in range(columns):
            occurrence = row * columns + column
            occurrences.append(Occurrence(types[occurrence], row * config.q, column))
            if row == 0:
                incoming[occurrence, 0] = (ENCODER,)
            else:
                previous = (row - 1) * columns
                sources = ((previous + column, last_phase),)
                if columns > 1:
                    neighbor = (column - 1) % columns
                    sources += ((previous + neighbor, last_phase - 1),)
                incoming[occurrence, 0] = sources
    readouts = tuple(((rows - 1) * columns + column, last_phase) for column in range(columns))
    return Placement(tuple(occurrences), incoming, readouts)

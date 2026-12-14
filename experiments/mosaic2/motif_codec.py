"""Bit-exact float32 dictionary + packed hard maps. No optimizer or logits.

python -m experiments.mosaic2.motif_codec checkpoint.json lamp.m2
"""

import argparse
import json
import struct
from pathlib import Path

import torch

from .graph import Graph

HEADER = struct.Struct("<6BIH")
GEOMETRIES = "A B C dilate bridge perm skip tri rect fork mix deep stages".split()
ADDRESSES = ["tile", "row", "edge", "patch"]


def _layout(header):
    version, geometry, address, w, d, bits, seed, n = HEADER.unpack(header)
    if version != 1 or not (n and bits <= 16 and w in (16, 32) and d in (4, 8)):
        raise ValueError("unsupported map header")
    if geometry >= len(GEOMETRIES) or address >= len(ADDRESSES):
        raise ValueError("unknown format")
    addr = ADDRESSES[address]
    name = GEOMETRIES[geometry]
    g = Graph(name, w, d, "tile" if addr == "patch" else addr, seed)
    routes = 0
    if addr == "patch":
        if g.E % 8 or g.D != 4 or g.P * 4 != g.E:
            raise ValueError("invalid patch graph")
        routes = g.E // 8
    return g, 1 << bits, n, [bits] * (g.S + routes) + [3] * routes


def pack(config, bank, indices):
    """config as in Mosaic.export, bank [K,D], indices [N,S+R]."""
    k = config["k"]
    if k <= 0 or k & (k - 1):
        raise ValueError("expected power of two")
    header = HEADER.pack(
        1,
        GEOMETRIES.index(config["geometry"]),
        ADDRESSES.index(config["address"]),
        config["width"],
        config["depth"],
        k.bit_length() - 1,
        config["layout_seed"],
        len(indices),
    )
    g, _, _, widths = _layout(header)
    bank = torch.as_tensor(bank, dtype=torch.float32, device="cpu")
    if bank.shape != (k, g.D):
        raise ValueError("wrong bank dimensions")
    out = bytearray(header)
    out.extend(struct.pack(f"<{k*g.D}f", *bank.flatten().tolist()))
    acc = pos = 0
    for row in indices:
        for value, b in zip(row, widths, strict=True):
            if int(value) != value or not 0 <= value < 1 << b:
                raise ValueError("index out of range")
            acc |= int(value) << pos
            pos += b
            while pos >= 8:
                out.append(acc & 255)
                acc >>= 8
                pos -= 8
    if pos:
        out.append(acc)
    return bytes(out)


def unpack(payload):
    """Return CPU graph, dictionary, and integer map with route suffix."""
    g, k, n, widths = _layout(payload[: HEADER.size])
    start = HEADER.size + 4 * k * g.D
    if len(payload) != start + (n * sum(widths) + 7) // 8:
        raise ValueError("incorrect length")
    values = struct.unpack_from(f"<{k*g.D}f", payload, HEADER.size)
    bank = torch.tensor(values, dtype=torch.float32).view(k, g.D)
    rows = []
    acc = pos = 0
    stream = iter(payload[start:])
    for _ in range(n):
        row = []
        for b in widths:
            while pos < b:
                acc |= next(stream) << pos
                pos += 8
            row.append(acc & ((1 << b) - 1))
            acc >>= b
            pos -= b
        rows.append(row)
    if acc:
        raise ValueError("nonzero final padding")
    return g, bank, torch.tensor(rows, dtype=torch.long)


def run(payload, x):
    g, bank, ids = unpack(payload)
    slots = g.slot.expand(len(ids), -1)
    if ids.size(1) > g.S:
        routes = ids[:, g.S + g.E // 8 :]
        slots = slots.clone()
        for task, route in enumerate(routes.tolist()):
            for i, j in enumerate(route):
                slots[task, 8 * i + j] = g.S + i
    weights = bank[ids.gather(1, slots), g.coord]
    return g(x, weights)


def from_json(record):
    if "config" in record:
        payload = pack(record["config"], record["bank"], [record["indices"]])
        if "pred" in record:
            y = run(payload, torch.tensor([record["x"]], dtype=torch.float32))
            torch.testing.assert_close(y[0], torch.tensor(record["pred"]), atol=2e-5, rtol=2e-5)
        return payload
    if len(record["bank"]) != 1:
        raise ValueError("need one shared bank")
    config = dict(record, width=record["W"], depth=record["L"])
    payload = pack(config, record["bank"][0], record["indices"])
    assert (
        len(payload)
        == HEADER.size
        + (record["bank_bits"] + len(record["indices"]) * record["map_bits"] + 7) // 8
    )
    _, bank, indices = unpack(payload)
    assert indices.tolist() == record["indices"] and bank.tolist() == record["bank"][0]
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    blob = from_json(json.loads(args.checkpoint.read_text(encoding="utf8")))
    args.output.write_bytes(blob)
    print(len(blob), "bytes")

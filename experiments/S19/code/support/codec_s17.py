"""S17 binary codec. Inference contains fixed 4+4-bit codes and no training state."""
from dataclasses import dataclass
from pathlib import Path
import os
import struct

import numpy as np
import torch

from model_s17 import (ByteLM, FF, GROUP, INVENTORY, LEVELS, PROJECTIONS, ROUTER_SHAPE, TILES,
                       VECTORS, WIDTH, gather, materialize, scalar_weight)
from runtime_s17 import guard, scratch_path, sha


MAGIC = b"S17VQ001"
HEADER = struct.Struct("<8sBH")
SCALAR, ROUTED = 0, 1
G64 = FF * WIDTH // GROUP


@dataclass(frozen=True)
class Package:
    kind: int
    codes: torch.Tensor
    affine: torch.Tensor
    dense: dict
    books: torch.Tensor | None = None
    router: torch.Tensor | None = None


def fp_bytes(tensor, dtype):
    array = tensor.detach().numpy().astype(dtype, copy=False)
    if not np.isfinite(array).all():
        raise ValueError("Nonfinite serialized parameter")
    return array.tobytes()


def bitpack(values, width):
    if width == 0:
        if np.any(values):
            raise ValueError("Nonzero code in zero-bit section")
        return b""
    if np.any(values < 0) or np.any(values >= (1 << width)):
        raise ValueError("Code out of range")
    bits = (values[:, None].astype(np.uint16) >> np.arange(width, dtype=np.uint16)) & 1
    return np.packbits(bits.reshape(-1).astype(np.uint8), bitorder="little").tobytes()


def dense_state(model):
    projected = tuple(label + "." for label, _, _ in model.projections())
    return {name: tensor.detach() for name, tensor in model.state_dict().items()
            if name not in ("bank", "router") and not name.startswith(projected)}


@torch.no_grad()
def capture(model):
    modules = model.projection_modules()
    dense = dense_state(model)
    if model.mode == "scalar":
        return Package(SCALAR, torch.stack([part.codes for part in modules]),
                       torch.stack([part.affine() for part in modules]), dense)
    return Package(ROUTED, model.hard_ids(), torch.stack([part.scale() for part in modules]),
                   dense, model.bank.detach(), model.router.detach())


def encode(package):
    sections = {}
    dense = b"".join(fp_bytes(value, "<f4") for value in package.dense.values())
    if package.kind == SCALAR:
        nibble = package.codes.numpy().reshape(-1)
        sections["packed_indices"] = bitpack(nibble, 4)
        sections["group_affine_fp16"] = fp_bytes(package.affine, "<f2")
        shared_count = 0
    else:
        router = package.router.numpy().reshape(-1)
        count = np.bincount(router, minlength=package.books.shape[0])
        shared_mask = count[router] > 1
        shared_positions = np.nonzero(shared_mask)[0]
        shared_order = dict.fromkeys(router[shared_positions].tolist())
        shared_ids = list(shared_order)
        shared_count = len(shared_ids)
        common_code = {slot: index for index, slot in enumerate(shared_ids)}
        selectors = np.array([common_code[slot] for slot in router[shared_positions]], np.int64)
        sections["shared_mask"] = bitpack(shared_mask, 1) if shared_count else b""
        sections["router_table"] = bitpack(selectors, (shared_count - 1).bit_length()) if shared_count else b""
        sections["shared_slots_fp16"] = fp_bytes(package.books[shared_ids], "<f2")
        sections["private_slots_fp16"] = fp_bytes(package.books[router[~shared_mask]], "<f2")
        codes = package.codes.numpy().astype(np.uint8)
        if int(codes.max()) >= LEVELS:
            raise ValueError("Invalid 4-bit routed address")
        sections["packed_indices"] = (codes[:, :, 0] | (codes[:, :, 1] << 4)).tobytes()
        sections["group_scales_fp16"] = fp_bytes(package.affine, "<f2")
    sections["other_weights_fp32"] = dense
    header = HEADER.pack(MAGIC, package.kind, shared_count)
    return header + b"".join(sections.values()), {"header": len(header), **{k: len(v) for k, v in sections.items()}}


class Reader:
    def __init__(self, raw):
        self.raw = memoryview(raw)
        self.position = 0

    def take(self, size):
        start = self.position
        self.position += size
        if self.position > len(self.raw):
            raise ValueError("Truncated S17 section")
        return self.raw[start:self.position]

    def floating(self, dtype, shape):
        values = np.frombuffer(self.take(int(np.prod(shape)) * np.dtype(dtype).itemsize), dtype=dtype)
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite decoded S17 weight")
        return torch.from_numpy(values.astype(np.float32).reshape(shape))

    def bits(self, count, width):
        if width == 0:
            return np.zeros(count, np.int64)
        bit_count = count * width
        packed = np.frombuffer(self.take((bit_count + 7) // 8), np.uint8)
        unpacked = np.unpackbits(packed, bitorder="little")
        if np.any(unpacked[bit_count:]):
            raise ValueError("Noncanonical S17 padding")
        bits = unpacked[:bit_count].reshape(count, width)
        return bits.astype(np.int64) @ (1 << np.arange(width))


@torch.no_grad()
def decode_bytes(raw):
    data = Reader(raw)
    magic, kind, shared = HEADER.unpack(data.take(HEADER.size))
    if magic != MAGIC or kind not in (SCALAR, ROUTED) or shared > INVENTORY // 2:
        raise ValueError("Invalid S17 format header")
    with torch.random.fork_rng(devices=[]):
        model = ByteLM()
    router = books = None
    if kind == ROUTED:
        router_ids = np.arange(INVENTORY, dtype=np.int64)
        mask = data.bits(INVENTORY, 1).astype(bool) if shared else np.zeros(INVENTORY, bool)
        marked = int(mask.sum())
        if marked < 2 * shared:
            raise ValueError("S17 shared slot without two consumers")
        selectors = data.bits(marked, (shared - 1).bit_length()) if shared else np.zeros(0, np.int64)
        if shared:
            if np.any(selectors >= shared) or np.any(np.bincount(selectors, minlength=shared) < 2):
                raise ValueError("Invalid S17 router selector")
        router_ids[mask] = selectors
        router_ids[~mask] = shared + np.arange(INVENTORY - marked)
        router = torch.from_numpy(router_ids.reshape(ROUTER_SHAPE))
        common = data.floating("<f2", (shared, 2))
        private = data.floating("<f2", (INVENTORY - marked, 2))
        books = torch.cat((common, private))
        packed = np.frombuffer(data.take(PROJECTIONS * TILES * VECTORS), np.uint8)
        pairs = np.stack((packed & 15, packed >> 4), axis=1).reshape(PROJECTIONS, TILES, VECTORS, 2)
        codes = torch.from_numpy(pairs.transpose(0, 1, 3, 2).copy()).long()
        affine = data.floating("<f2", (PROJECTIONS, G64))
        for index, projection in enumerate(model.projection_modules()):
            vectors = gather(books[router[index]], codes[index])
            projection.weight.copy_(materialize(vectors, affine[index]))
    else:
        if shared:
            raise ValueError("Scalar S17 package has shared slots")
        codes = torch.from_numpy(data.bits(PROJECTIONS * FF * WIDTH, 4).reshape(PROJECTIONS, G64, GROUP))
        affine = data.floating("<f2", (PROJECTIONS, G64, 2))
        for index, projection in enumerate(model.projection_modules()):
            projection.weight.copy_(scalar_weight(codes[index], affine[index]))
    state = dense_state(model)
    for name, destination in state.items():
        destination.copy_(data.floating("<f4", tuple(destination.shape)))
    if data.position != len(raw):
        raise ValueError("Unpaid trailing bytes in S17 file")
    return model.eval(), Package(kind, codes, affine, state, books, router)


@torch.no_grad()
def write_model(path, model):
    path = scratch_path(path)
    content, ledger = encode(capture(model))
    guard(len(content))
    stage = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with stage.open("xb") as stream:
            stream.write(content)
        stage.replace(path)
    finally:
        stage.unlink(missing_ok=True)
    total = path.stat().st_size
    if total != sum(ledger.values()):
        raise ValueError("S17 package section sizes disagree with disk")
    return {"name": path.name, "sha256": sha(path), "bytes": total, "sections": ledger}


def decode_model(path):
    path = scratch_path(path)
    if path.stat().st_size > 1_000_000:
        raise ValueError("Oversized S17 package")
    return decode_bytes(path.read_bytes())[0]


def check_roundtrip(path, expected):
    path = scratch_path(path)
    raw = path.read_bytes()
    if sha(path) != expected["sha256"] or len(raw) != expected["bytes"]:
        raise ValueError("S17 package identity mismatch")
    model, decoded = decode_bytes(raw)
    encoded, ledger = encode(decoded)
    if encoded != raw or ledger != expected["sections"]:
        raise ValueError("S17 binary roundtrip failed")
    return model

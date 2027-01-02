"""Q12-C S19-style local VQ and byte-bound overlays for fixed Qwen MLP rows."""

import hashlib
from pathlib import Path
import struct
import sys

import torch
from torch import nn
from torch.nn import functional as F

MODES = {"vq": b"Q12CVQ01", "address": b"Q12CAD01", "vq_lora": b"Q12CLR01", "bf16_lora": b"Q12CBF01"}
HEADER = struct.Struct("<8s32sHHHHH")
MOUNT = struct.Struct("<HBBI")
LAYERS = (16, 22, 27)
ROWS = 768
WIDTH = 1024
TILE = 16
ENTRIES = 16
PROJECTIONS = ("gate_proj", "up_proj")


def sha_file(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def raw(tensor):
    if sys.byteorder != "little":
        raise RuntimeError("binary ABI requires little-endian tensors")
    return tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()


def tensor(data, dtype, *shape):
    return torch.frombuffer(bytearray(data), dtype=dtype).reshape(shape)


def pack_ids(ids):
    ids = ids.detach().flatten().to(torch.uint8)
    if len(ids) % 2 or (ids >= ENTRIES).any():
        raise ValueError("bad VQ addresses")
    return raw(ids[0::2] | (ids[1::2] << 4))


def unpack_ids(data):
    packed = tensor(data, torch.uint8, -1)
    return torch.stack((packed & 15, packed >> 4), dim=1).flatten().long()


class Format:
    def __init__(self, layers=LAYERS, rows=ROWS, width=WIDTH):
        self.mounts = tuple((layer, projection) for layer in layers for projection in range(len(PROJECTIONS)))
        self.rows = rows
        self.width = width
        self.tiles = rows * width // TILE
        if rows <= 0 or width % TILE or self.tiles % 2:
            raise ValueError("unsupported tile layout")

    def ranks(self):
        # Identical row geometry means each unit of rank costs the same.
        per_rank = 2 * (self.rows + self.width)
        total = min(len(self.mounts) * min(self.rows, self.width),
                    len(self.mounts) * (self.tiles // 2) // per_rank)
        small, extra = divmod(total, len(self.mounts))
        if small == 0:
            raise ValueError("full address payload does not fund rank one at every mount")
        return tuple(small + (i < extra) for i in range(len(self.mounts)))

    def lengths(self, kind, rank):
        if kind == "vq":
            return ENTRIES * TILE * 2, self.tiles * 2, self.tiles // 2
        if kind == "address":
            return (self.tiles // 2,)
        return 2 * rank * self.width, 2 * self.rows * rank

    def records(self, kind):
        ranks = self.ranks() if kind.endswith("_lora") else (0,) * len(self.mounts)
        return tuple(zip(self.mounts, ranks, strict=True))

    def encode(self, kind, parent, payloads):
        header = HEADER.pack(MODES[kind], bytes.fromhex(parent), self.rows,
                             self.width, TILE, ENTRIES, len(self.mounts))
        chunks = [header]
        for ((layer, projection), rank), fields in zip(self.records(kind), payloads, strict=True):
            if tuple(map(len, fields)) != self.lengths(kind, rank):
                raise ValueError("wrong payload section size")
            chunks.extend((MOUNT.pack(layer, projection, rank, sum(map(len, fields))), *fields))
        return b"".join(chunks)

    def decode(self, kind, parent, data):
        # Independent reader checks every field, including mount order and parent.
        expected = (MODES[kind], bytes.fromhex(parent), self.rows, self.width,
                    TILE, ENTRIES, len(self.mounts))
        if len(data) < HEADER.size or HEADER.unpack_from(data) != expected:
            raise ValueError("overlay ABI or parent mismatch")
        decoded, offset = [], HEADER.size
        for (layer, projection), rank in self.records(kind):
            sizes = self.lengths(kind, rank)
            if len(data) - offset < MOUNT.size + sum(sizes):
                raise ValueError("truncated mount")
            if MOUNT.unpack_from(data, offset) != (layer, projection, rank, sum(sizes)):
                raise ValueError("unexpected mount or rank")
            offset += MOUNT.size
            fields = []
            for size in sizes:
                fields.append(data[offset:offset + size])
                offset += size
            decoded.append(fields)
        if offset != len(data):
            raise ValueError("unparsed overlay bytes")
        return decoded

    def ledger(self, kind):
        names = {"vq": ("codebook", "scales", "addresses"), "address": ("addresses",),
                 "vq_lora": ("A", "B"), "bf16_lora": ("A", "B")}[kind]
        out = {"header_and_mounts": HEADER.size + MOUNT.size * len(self.mounts)}
        for _, rank in self.records(kind):
            for name, length in zip(names, self.lengths(kind, rank), strict=True):
                out[name] = out.get(name, 0) + length
        out["total"] = sum(out.values())
        return out


def distances(values, centers):
    return centers.square().sum(-1) - 2 * (values @ centers.T)


@torch.no_grad()
def fit(weight, seed):
    values = weight.float().reshape(-1, TILE)
    scales = values.square().mean(-1, keepdim=True).sqrt().clamp_min(1e-7).half()
    unit = values / scales.float()
    rng = torch.Generator(device="cpu").manual_seed(seed)
    sample = unit[torch.randperm(len(unit), generator=rng)[:16384].to(unit.device)]
    centers = sample[torch.randperm(len(sample), generator=rng)[:ENTRIES].to(unit.device)]
    for _ in range(12):
        labels = distances(sample, centers).argmin(-1)
        members = F.one_hot(labels, ENTRIES).float()
        counts = members.sum(0)[:, None]
        centers = torch.where(counts > 0, (members.T @ sample) / counts.clamp_min(1), centers)
    centers = centers.half()
    ids = distances(unit, centers.float()).argmin(-1)
    return raw(centers), raw(scales), pack_ids(ids)


class Projection(nn.Module):
    def __init__(self, source, fmt):
        super().__init__()
        if source.bias is not None or source.weight.shape[1] != fmt.width or source.weight.shape[0] < fmt.rows:
            raise ValueError("unexpected Qwen projection geometry")
        self.source = source
        self.enabled = True
        self.mode = "native"
        self.rows = fmt.rows
        self.width = fmt.width

    @property
    def native(self):
        return self.source.weight[:self.rows]

    def load_base(self, fields):
        bank, scales, ids = fields
        device = self.native.device
        self.bank = tensor(bank, torch.float16, ENTRIES, TILE).to(device=device, dtype=torch.float32)
        self.scales = tensor(scales, torch.float16, -1, 1).to(device=device, dtype=torch.float32)
        self.ids = unpack_ids(ids).to(device)
        self.base = self.materialize_ids(self.ids)

    def materialize_ids(self, ids):
        return (self.bank[ids] * self.scales).reshape(self.rows, self.width).to(self.native.dtype)

    def reset_training(self, kind, rank, seed):
        self.mode = kind
        # Each arm reinstalls only its own trainable state.
        device = self.native.device
        self.coordinates = self.a = self.b = None
        if kind == "address":
            unit = self.native.float().reshape(-1, TILE) / self.scales
            logits = -distances(unit, self.bank) / TILE
            if not torch.equal(logits.argmax(-1), self.ids):
                raise RuntimeError("initial address surrogate does not match physical base")
            self.coordinates = nn.Parameter(logits)
            return [self.coordinates]
        if kind.endswith("_lora"):
            rng = torch.Generator().manual_seed(seed)
            self.a = nn.Parameter((torch.randn(rank, self.width, generator=rng) * 0.02).to(device))
            self.b = nn.Parameter(torch.zeros(self.rows, rank, device=device))
            return [self.a, self.b]
        return []

    def overlay(self):
        if self.mode == "address":
            ids = self.coordinates.argmax(-1)
            hard = self.bank[ids]
            if torch.is_grad_enabled():
                soft = self.coordinates.softmax(-1) @ self.bank
                hard = hard + (soft - soft.detach())
            return (hard * self.scales).reshape(self.rows, self.width).to(self.native.dtype)
        if self.mode.endswith("_lora"):
            a = self.a.to(torch.bfloat16).float()
            b = self.b.to(torch.bfloat16).float()
            base = self.native if self.mode == "bf16_lora" else self.base
            return (base.float() + b @ a).to(self.native.dtype)
        if self.mode == "deployed":
            return self.deployed
        return self.base if self.mode == "vq" else self.native

    def export(self):
        if self.mode == "address":
            return (pack_ids(self.coordinates.argmax(-1)),)
        return raw(self.a.to(torch.bfloat16)), raw(self.b.to(torch.bfloat16))

    def deploy(self, kind, fields, rank):
        if kind == "address":
            patch = self.materialize_ids(unpack_ids(fields[0]).to(self.native.device))
        else:
            a = tensor(fields[0], torch.bfloat16, rank, self.width).to(self.native.device).float()
            b = tensor(fields[1], torch.bfloat16, self.rows, rank).to(self.native.device).float()
            base = self.native if kind == "bf16_lora" else self.base
            patch = (base.float() + b @ a).to(self.native.dtype)
        self.deployed = patch
        self.coordinates = self.a = self.b = None
        self.mode = "deployed"

    def forward(self, inputs):
        if not self.enabled or self.mode == "native":
            return self.source(inputs)
        return F.linear(inputs, torch.cat((self.overlay(), self.source.weight[self.rows:]), dim=0))


def mount(model, fmt):
    model.requires_grad_(False)
    result = []
    for layer, column in fmt.mounts:
        mlp = model.model.layers[layer].mlp
        name = PROJECTIONS[column]
        projection = Projection(getattr(mlp, name), fmt)
        setattr(mlp, name, projection)
        result.append(projection)
    return result

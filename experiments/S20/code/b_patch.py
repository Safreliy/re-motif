"""Paid B patch encoding, decoding and physical invariants."""

from dataclasses import dataclass
from pathlib import Path
import struct

import numpy as np
import torch

from a_base import BASE_BYTES, CONTEXT, DEPTH, DIM, SHAPE, WIDTH, q11, reencode, restore, sha, tensor_sha
from b_data import CFG

MAGIC = b"S20B"
HEADER = struct.Struct("<4sBBH32s")
VERSION = 1
ADDRESSES, LOWRANK, WIDER = 1, 2, 3
KINDS = {"address": ADDRESSES, "ste": ADDRESSES, "lowrank": LOWRANK, "wider": WIDER}
FULL_HEADER = bytes((0xB0, DEPTH, 0))
DENSE_BYTES = BASE_BYTES - 131072 - 65536 - 4096 + 4 * DIM * WIDTH * 2
PAYLOAD_BYTES = CFG["patch"]["payload_bytes"]
INDEX_SHAPE = (DEPTH * 2 * WIDTH // 4, 2, 2 * DIM)
FACTOR_SCALE = CFG["lowrank"]["delta_scale"]


@dataclass(frozen=True)
class FactorSpec:
    target: tuple | str
    out_size: int
    in_size: int
    rank: int

    @property
    def shapes(self):
        return (self.out_size, self.rank), (self.rank, self.in_size)


def factor_specs(kind):
    targets = [(layer, projection) for layer in range(DEPTH) for projection in range(2)]
    sizes = [(WIDTH, DIM), (DIM, WIDTH)] * DEPTH
    if kind == LOWRANK:
        return [FactorSpec(target, *size, rank)
                for target, size, rank in zip(targets, sizes,
                                              CFG["lowrank"]["ranks_in_layer_and_projection_order"],
                                              strict=True)] + [FactorSpec((0, 0), DIM, DIM, 1)]
    if kind == WIDER:
        rank = CFG["secondary"]["wider_factor_rank"]
        specs = [FactorSpec(target, *size, rank) for target, size in zip(targets, sizes, strict=True)]
        for i in range(DEPTH):
            specs.extend((FactorSpec(f"blocks.{i}.qkv.weight", 3 * DIM, DIM, rank),
                          FactorSpec(f"blocks.{i}.proj.weight", DIM, DIM, rank)))
        return specs
    raise ValueError("Unknown factor encoding")


def tuned_weights(base, specs, tensors):
    layers = [[base.weights[i, 0], base.weights[i, 1].T] for i in range(DEPTH)]
    dense = {}
    for spec, (left, right) in zip(specs, tensors, strict=True):
        delta = (left @ right) * FACTOR_SCALE
        if isinstance(spec.target, str):
            dense[spec.target] = base.net.get_parameter(spec.target) + delta
        else:
            i, j = spec.target
            params = layers[i][j]
            if delta.shape != params.shape:
                delta = torch.nn.functional.pad(delta, (0, 0, 0, params.shape[0] - delta.shape[0]))
            layers[i][j] = params + delta
    return torch.stack([torch.stack((up, down.T)) for up, down in layers]), dense


def fp16(tensor):
    return tensor.detach().to(torch.float16).numpy().astype("<f2", copy=False).tobytes()


def pack_indices(indices):
    if tuple(indices.shape) != INDEX_SHAPE or indices.min() < 0 or indices.max() > 15:
        raise ValueError("Invalid address shape or range")
    lo, hi = indices.to(torch.uint8).unbind(1)
    return (lo + 16 * hi).numpy().tobytes()


def pack_patch(method, base_sha256, payload):
    if len(payload) != PAYLOAD_BYTES:
        raise ValueError("Wrong paid payload size")
    return HEADER.pack(MAGIC, VERSION, KINDS[method], 0, bytes.fromhex(base_sha256)) + payload


def safe_path(scratch, relative):
    path = (scratch / relative).resolve()
    if not path.is_relative_to(scratch.resolve()):
        raise ValueError("Artifact path escapes run scratch")
    return path


@dataclass
class Decoded:
    base: object
    weights: torch.Tensor
    dense: dict
    indices: torch.Tensor | None = None
    full_net: torch.nn.Module | None = None

    def predict(self, x):
        if self.full_net is not None:
            return self.full_net(x, self.weights)
        if self.dense:
            return torch.func.functional_call(self.base.net, self.dense, (x, self.weights))
        return self.base.net(x, self.weights)

    @property
    def output_weights_sha256(self):
        extra = list(self.full_net.state_dict().values()) if self.full_net is not None else list(self.dense.values())
        return tensor_sha([self.weights, *extra])


@torch.no_grad()
def decode(base, raw, method, base_sha256):
    if method == "full":
        if len(raw) != DENSE_BYTES or raw[:3] != FULL_HEADER:
            raise ValueError("Invalid B dense ceiling package")
        vocab = np.frombuffer(raw, dtype="<i4", offset=3, count=len(base.vocab))
        if not np.array_equal(vocab, base.vocab):
            raise ValueError("Unexpected dense ceiling vocabulary")
        values = np.frombuffer(raw, dtype="<f2", offset=3 + vocab.nbytes)
        with torch.random.fork_rng(devices=[]):
            net = q11.Net(DEPTH)
        state = {}
        offset = 0
        for name, template in net.state_dict().items():
            stop = offset + template.numel()
            state[name] = torch.from_numpy(values[offset:stop].astype("<f4").reshape(template.shape))
            offset = stop
        net.load_state_dict(state)
        net.eval().requires_grad_(False)
        weights = torch.from_numpy(values[offset:].astype("<f4").reshape(SHAPE))
        if raw != FULL_HEADER + vocab.tobytes() + b"".join(fp16(t) for t in (*state.values(), weights)):
            raise ValueError("Dense ceiling byte roundtrip failed")
        return Decoded(base, weights, {}, full_net=net)
    if len(raw) != HEADER.size + PAYLOAD_BYTES:
        raise ValueError("Invalid physical patch length")
    magic, version, kind, reserved, bound_base = HEADER.unpack_from(raw)
    if (magic, version, kind, reserved, bound_base.hex()) != (MAGIC, VERSION, KINDS[method], 0, base_sha256):
        raise ValueError("Invalid header or base binding")
    if kind == ADDRESSES:
        packed = np.frombuffer(raw, dtype=np.uint8, offset=HEADER.size)
        by_tile = torch.from_numpy(packed.copy()).view(INDEX_SHAPE[0], INDEX_SHAPE[2])
        indices = torch.stack((by_tile % 16, by_tile // 16), 1)
        weights = q11.unpack("private", SHAPE, (indices, base.book, base.maps, torch.empty(0)))
        if pack_indices(indices) != raw[HEADER.size:]:
            raise ValueError("Address byte roundtrip failed")
        return Decoded(base, weights, {}, indices=indices)
    entries = np.frombuffer(raw, dtype="<f2", offset=HEADER.size)
    pos = 0
    specs = factor_specs(kind)
    tensors = []
    for spec in specs:
        pair = []
        for shape in spec.shapes:
            n = int(np.prod(shape))
            pair.append(torch.from_numpy(entries[pos:pos + n].astype("<f4").reshape(shape)))
            pos += n
        tensors.append(pair)
    if pos != len(entries) or b"".join(fp16(t) for pair in tensors for t in pair) != raw[HEADER.size:]:
        raise ValueError("Factor byte roundtrip failed")
    weights, dense = tuned_weights(base, specs, tensors)
    return Decoded(base, weights, dense)


def write_atomic(path, raw):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(raw)
    tmp.replace(path)


def load_model(scratch, receipt):
    donor = receipt["base"]
    base_path = safe_path(scratch, donor["scratch_relative_path"])
    if base_path.stat().st_size != donor["file_bytes"] or donor["file_bytes"] != BASE_BYTES:
        raise ValueError("Base byte ledger mismatch")
    base = restore(base_path, donor["file_sha256"])
    if base.non_address_sha256 != donor["non_address_sha256"]:
        raise ValueError("Base non-address fingerprint mismatch")
    patch = receipt["patch"]
    if patch is None:
        return Decoded(base, base.weights, {}, indices=base.indices)
    raw = safe_path(scratch, patch["scratch_relative_path"]).read_bytes()
    if sha(raw) != patch["file_sha256"] or len(raw) != patch["file_bytes"]:
        raise ValueError("Physical patch differs from receipt")
    return decode(base, raw, receipt["method"], donor["file_sha256"])


def probe():
    return torch.arange(2 * CONTEXT).view(2, CONTEXT).remainder(256)


@torch.inference_mode()
def invariants(scratch, receipt, model):
    """Verify frozen base bytes and output after physically discarding the patch."""
    donor = receipt["base"]
    path = safe_path(scratch, donor["scratch_relative_path"])
    restored = restore(path, donor["file_sha256"])
    repacked, ledger = reencode(model.base)
    if repacked != path.read_bytes() or sum(ledger.values()) != len(repacked):
        raise ValueError("Exact base byte roundtrip failed")
    x = probe()
    before = restored.net(x, restored.weights)
    after = model.base.net(x, model.base.weights)
    if not torch.equal(before, after) or restored.non_address_sha256 != model.base.non_address_sha256:
        raise ValueError("Patch removal changed frozen tensors or logits")
    edited = model.predict(x)
    if not torch.isfinite(edited).all():
        raise ValueError("Non-finite reloaded logits")
    changed = int((model.indices != model.base.indices).sum()) if model.indices is not None else None
    output_changes = int((before != edited).sum())
    return dict(frozen_non_address_sha256=restored.non_address_sha256, exact_reencoded_base_sha256=sha(repacked),
                restored_logits_sha256=tensor_sha([after]), patched_logits_sha256=tensor_sha([edited]),
                output_weights_sha256=model.output_weights_sha256, changed_addresses=changed,
                changed_probe_logits=output_changes)

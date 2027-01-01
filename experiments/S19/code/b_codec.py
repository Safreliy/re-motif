"""S19 B: paid, verified portable address patches and dense baselines."""
from pathlib import Path
import json
import struct

from a_inputs import bind_inputs, digest

bind_inputs()
import torch
from codec_s17 import Reader, ROUTED, decode_bytes, encode, fp_bytes
from model_s17 import ByteLM

PATCH = struct.Struct("<8sB32s32sI")
STANDALONE = struct.Struct("<8sI")
DENSE_MAGIC = b"S19BFP01"
PATCH_MAGIC = b"S19BPT01"
LORA_MAGIC = b"S19BLA01"
ADDRESS, LOW_RANK = 1, 2

# 4608 half-precision scalars (9216 bytes), exactly one packed address image.
RANKS = {
    "blocks.0.qkv": 3, "blocks.0.out": 4, "blocks.0.gate": 3,
    "blocks.0.up": 2, "blocks.0.down": 2,
    "blocks.1.qkv": 3, "blocks.1.out": 3, "blocks.1.gate": 2,
    "blocks.1.up": 2, "blocks.1.down": 2,
    "head": 3,
}


def canonical(raw):
    model, pack = decode_bytes(raw)
    encoded, ledger = encode(pack)
    if pack.kind != ROUTED or encoded != raw:
        raise ValueError("B requires a canonical routed donor")
    return model, pack, ledger


def address_span(ledger):
    start = 0
    for name, length in ledger.items():
        if name == "packed_indices":
            return start, start + length
        start += length
    raise ValueError("Missing packed addresses")


def dense_bytes(model):
    return DENSE_MAGIC + b"".join(fp_bytes(tensor, "<f4") for tensor in model.state_dict().values())


@torch.no_grad()
def decode_dense(raw):
    if not raw.startswith(DENSE_MAGIC):
        raise ValueError("Invalid dense B checkpoint")
    with torch.random.fork_rng(devices=[]):
        model = ByteLM()
    reader = Reader(raw[len(DENSE_MAGIC):])
    for tensor in model.state_dict().values():
        tensor.copy_(reader.floating("<f4", tuple(tensor.shape)))
    if reader.position != len(reader.raw):
        raise ValueError("Unexpected dense B bytes")
    return model.eval()


def paid_patch(base, target, method, payload):
    return PATCH.pack(PATCH_MAGIC, method, bytes.fromhex(digest(base)),
                      bytes.fromhex(digest(target)), len(payload)) + payload


def address_payload(base, target, ledger):
    start, end = address_span(ledger)
    if len(base) != len(target) or base[:start] != target[:start] or base[end:] != target[end:]:
        raise ValueError("Address-only export changed other paid sections")
    return target[start:end]


def factor_delta(left, right):
    return (left @ right) * 2


@torch.no_grad()
def install_factors(model, payload):
    reader = Reader(payload)
    for path, rank in RANKS.items():
        weight = model.get_submodule(path).weight
        out_features, in_features = weight.shape
        left = reader.floating("<f2", (out_features, rank))
        right = reader.floating("<f2", (rank, in_features))
        weight.add_(factor_delta(left, right))
    if reader.position != len(payload):
        raise ValueError("Unexpected B factor bytes")
    return model


@torch.no_grad()
def decode_patch(base, physical, *, expected_method=None):
    if len(physical) < PATCH.size:
        raise ValueError("Truncated B patch")
    magic, method, base_sha, target_sha, length = PATCH.unpack_from(physical)
    payload = physical[PATCH.size:]
    if (magic != PATCH_MAGIC or method not in (ADDRESS, LOW_RANK)
            or (expected_method is not None and method != expected_method)
            or len(payload) != length or digest(base) != base_sha.hex()):
        raise ValueError("Invalid B patch header or donor identity")
    model, _, ledger = canonical(base)
    start, end = address_span(ledger)
    if length != end - start:
        raise ValueError("B patch violates fixed payload size")
    if method == ADDRESS:
        target = base[:start] + payload + base[end:]
        model, _, _ = canonical(target)
    else:
        model = install_factors(model, payload)
        target = dense_bytes(model)
    if digest(target) != target_sha.hex():
        raise ValueError("B patched target digest mismatch")
    return model, target


def lora_standalone(base, physical):
    return STANDALONE.pack(LORA_MAGIC, len(base)) + base + physical


def decode_lora_standalone(raw):
    if len(raw) < STANDALONE.size:
        raise ValueError("Truncated standalone B low-rank package")
    magic, base_size = STANDALONE.unpack_from(raw)
    end = STANDALONE.size + base_size
    if magic != LORA_MAGIC or end + PATCH.size >= len(raw):
        raise ValueError("Invalid standalone B low-rank package")
    return decode_patch(raw[STANDALONE.size:end], raw[end:], expected_method=LOW_RANK)[0]


def checked_read(entry, scratch):
    root = Path(scratch).resolve(strict=True)
    path = root / entry["scratch_relative_path"]
    if path.is_symlink() or not path.resolve(strict=True).is_relative_to(root):
        raise ValueError("B file escaped run scratch")
    raw = path.read_bytes()
    if len(raw) != entry["bytes"] or digest(raw) != entry["sha256"]:
        raise ValueError(f"B file size or digest mismatch: {path.name}")
    return raw


@torch.no_grad()
def load_route(manifest, seed, profile, scratch):
    """Load one C route from a B manifest; the WT route is the unchanged A model."""
    entry = json.loads(Path(manifest).read_bytes())["seeds"][str(seed)]
    base = checked_read(entry["base"], scratch)
    if profile == "wt":
        return canonical(base)[0]
    patch = checked_read(entry["patches"][profile], scratch)
    return decode_patch(base, patch, expected_method=ADDRESS)[0]


class AddressSwitcher:
    """Reuse one inference model; only replace the four materialized gate/up matrices."""

    def __init__(self, base, routes):
        self.model = canonical(base)[0]
        self.weights = {"wt": [part.weight.detach().clone()
                               for part in self.model.projection_modules()]}
        for profile, patch in routes.items():
            if profile == "wt":
                raise ValueError("WT is the base route")
            model, _ = decode_patch(base, patch, expected_method=ADDRESS)
            self.weights[profile] = [part.weight.detach().clone()
                                     for part in model.projection_modules()]

    @torch.no_grad()
    def switch(self, profile):
        for part, value in zip(self.model.projection_modules(), self.weights[profile], strict=True):
            part.weight.copy_(value)
        return self.model

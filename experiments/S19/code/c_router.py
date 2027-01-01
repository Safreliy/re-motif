"""Compact byte-prefix classifiers and their paid, loadable wire format."""
from dataclasses import dataclass
from pathlib import Path
import json
import struct

import numpy as np

from a_inputs import digest

HERE = Path(__file__).resolve().parent
PROTOCOL = HERE / "c_protocol.json"
B_LOCK = HERE / "b_lock.json"
B_PATCHES = HERE / "b_patches.json"
B_PROTOCOL = HERE / "b_protocol.json"
FAMILIES = ("logistic", "bigram_nb")
MAGIC = b"S19CR001"
HEADER = struct.Struct("<8sBHHHH")
UNTUNED = 65535


def protocol():
    cfg = json.loads(PROTOCOL.read_bytes())
    for path, field in ((B_LOCK, "b_lock_sha256"), (B_PATCHES, "b_patches_sha256")):
        if digest(path.read_bytes()) != cfg[field]:
            raise ValueError(f"C pinned digest differs for {path.name}")
    b_lock = json.loads(B_LOCK.read_bytes())
    if (b_lock["routes_sha256"] != cfg["b_patches_sha256"]
            or digest(B_PROTOCOL.read_bytes()) != b_lock["protocol_sha256"]):
        raise ValueError("C is not bound to the B routes and windows from B's final lock")
    return cfg


def features(prefix, family, width, bins):
    """Only a fixed-width, already observed byte string crosses this boundary."""
    if type(prefix) is not bytes or len(prefix) != width:
        raise ValueError("The selector requires exactly the observed byte prefix")
    mask = bins - 1
    pairs = tuple((((x * 257 + y) * 2246822519) >> 11) & mask
                  for x, y in zip(prefix, prefix[1:]))
    if family == "bigram_nb":
        return pairs
    if family != "logistic":
        raise ValueError("Unknown C family")
    singles = tuple(((x * 2654435761) >> 15) & mask for x in prefix)
    triples = tuple(((((x * 257 + y) * 257 + z) * 1597334677) >> 19) & mask
                    for x, y, z in zip(prefix, prefix[1:], prefix[2:]))
    return singles + pairs + triples


@dataclass(frozen=True)
class Router:
    family: str
    width: int
    weights: np.ndarray
    bias: np.ndarray
    threshold_milli: int

    def predict(self, prefix):
        indices = features(prefix, self.family, self.width, self.weights.shape[1])
        scores = self.weights[:, indices].sum(axis=1, dtype=np.float64) + self.bias
        label = int(scores.argmax())
        confidence = 1.0 / float(np.exp(scores - scores[label]).sum())
        return label, confidence

    def choose(self, prefix):
        if self.threshold_milli == UNTUNED:
            raise ValueError("C router has no frozen decision threshold")
        label, probability = self.predict(prefix)
        abstained = probability * 1000 < self.threshold_milli
        return (0 if abstained else label), abstained


def encode(family, cfg, weights, bias, threshold=UNTUNED):
    width, bins, scale = (cfg[key] for key in ("prefix_bytes", "feature_bins", "weight_quantization"))
    if weights.shape != (4, bins) or bias.shape != (4,) or threshold not in (*cfg["thresholds_per_mille"], UNTUNED):
        raise ValueError("C router shape or threshold differs from protocol")
    packed = []
    for data in (weights, bias):
        fixed = np.rint(data * scale)
        if not np.isfinite(fixed).all() or fixed.min() < -32768 or fixed.max() > 32767:
            raise ValueError("C coefficients cannot be represented without clipping")
        packed.append(fixed.astype("<i2").tobytes())
    return HEADER.pack(MAGIC, FAMILIES.index(family), width, bins, scale, threshold) + b"".join(packed)


def decode(raw, cfg, expected_family):
    if len(raw) < HEADER.size:
        raise ValueError("Truncated C router")
    magic, method, width, bins, scale, threshold = HEADER.unpack_from(raw)
    if (magic != MAGIC or method != FAMILIES.index(expected_family)
            or (width, bins, scale) != tuple(cfg[k] for k in ("prefix_bytes", "feature_bins", "weight_quantization"))
            or bins < 2 or bins & (bins - 1)
            or len(raw) != HEADER.size + 2 * (4 * bins + 4)
            or threshold not in (*cfg["thresholds_per_mille"], UNTUNED)):
        raise ValueError("Invalid paid C router header or payload size")
    values = np.frombuffer(raw, dtype="<i2", offset=HEADER.size).astype(np.float64) / scale
    values.setflags(write=False)
    return Router(expected_family, width, values[:-4].reshape(4, bins), values[-4:], threshold)


def freeze(raw, cfg, family, threshold):
    old = decode(raw, cfg, family)
    if old.threshold_milli != UNTUNED or threshold not in cfg["thresholds_per_mille"]:
        raise ValueError("C threshold can only be set on an untuned candidate")
    updated = raw[:HEADER.size - 2] + struct.pack("<H", threshold) + raw[HEADER.size:]
    decode(updated, cfg, family)
    return updated

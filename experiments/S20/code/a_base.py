"""Pinned private-grid S20 base import and file-level restoration checks."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import os
import resource
import sys

import numpy as np
import torch

INPUT = Path(os.environ.get("S20_INPUT", "inputs/s20")).resolve()
PANEL_REFERENCE = Path(os.environ.get("S20_PANEL_REFERENCE", "inputs/s19")).resolve()
INPUT_PIN = "296cd29e3c3bf4df9a92437643fa97851fa0af7ee82f93673b8097be08b8d9b4"
CONTEXT, VOCAB_SIZE, WIDTH, DIM, DEPTH = 48, 256, 512, 128, 2
BASE_BYTES = 545023
SHAPE = (DEPTH, 2, WIDTH, DIM)
HEADER = bytes((3, DEPTH, 0))
VOCAB = np.arange(447, dtype="<i4")  # v3 compatibility section, byte IDs are 0–255.


def sha(raw):
    return sha256(raw).hexdigest()


def verify_inputs():
    manifest = (INPUT / "SHA256SUMS").read_bytes()
    if sha(manifest) != INPUT_PIN:
        raise ValueError("S20 input manifest digest mismatch")
    for line in manifest.decode("ascii").splitlines():
        digest, name = line.split()
        if sha((INPUT / name).read_bytes()) != digest:
            raise ValueError(f"S20 input digest mismatch for {name}")


verify_inputs()
sys.path[1:1] = [str(INPUT), str(PANEL_REFERENCE)]
import causal as q11
import panel_s20 as panel

if Path(q11.__file__).resolve() != INPUT / "causal.py":
    raise ImportError("Unexpected S20 model module")
if Path(panel.__file__).resolve() != INPUT / "panel_s20.py":
    raise ImportError("Unexpected S20 panel module")
q11.layout(DIM)
q11.T, q11.V = CONTEXT, VOCAB_SIZE


def configure_runtime():
    """Use once in a CPU-slot entry point before tensor operations."""
    if not os.environ.get("S8_SCRATCH") or os.environ.get("OMP_NUM_THREADS") != "2":
        raise RuntimeError("Run under the two-thread S8 CPU slot")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)


def rss_bytes():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


def tensor_sha(values):
    digest = sha256()
    for value in values:
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


@dataclass
class Base:
    net: torch.nn.Module
    weights: torch.Tensor
    indices: torch.Tensor
    book: torch.Tensor
    maps: torch.Tensor
    vocab: np.ndarray

    @property
    def non_address_sha256(self):
        return tensor_sha([*self.net.state_dict().values(), self.book, self.maps])


@torch.no_grad()
def restore(path, expected_sha256):
    """Load a pinned S20 v3 donor identically for both training schedules."""
    raw = Path(path).read_bytes()
    if sha(raw) != expected_sha256 or len(raw) != BASE_BYTES or raw[:3] != HEADER:
        raise ValueError(f"Invalid S20 private-grid donor {path}")
    bank_parts = []
    # Reload creates a temporary randomly initialized Net before loading all tensors.
    with torch.random.fork_rng(devices=[]):
        vocab, net, weights = q11.reload(raw, torch.device("cpu"), bank_parts)
    if not np.array_equal(vocab, VOCAB):
        raise ValueError("Unexpected byte-vocabulary compatibility section")
    indices, book, maps, specialization = bank_parts
    if specialization.numel():
        raise ValueError("Unexpected specialization in A donor")
    net.eval().requires_grad_(False)
    return Base(net, weights, indices, book, maps, vocab)


class DecodedBank:
    """The package's frozen parts as input to the reference v3 exporter."""

    kind = "private"
    shape = SHAPE

    def __init__(self, base):
        self.base = base

    def __call__(self, *, export):
        if not export:
            raise ValueError("DecodedBank only implements export")
        return (self.base.indices, self.base.book, self.base.maps, torch.empty(0))


@torch.no_grad()
def reencode(base):
    raw, ledger, weights = q11.export(base.net, DecodedBank(base), base.vocab)
    if not torch.equal(base.weights, weights):
        raise ValueError("Decoded weights changed during re-encoding")
    return raw, ledger

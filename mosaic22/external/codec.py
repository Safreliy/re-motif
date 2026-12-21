"""Use the published gguf 0.19.0 Q4_0 codec for causal weight interventions."""
from importlib.metadata import version
import numpy as np


def codec(name):
    from gguf import GGMLQuantizationType
    from gguf.quants import dequantize, quantize

    if version("gguf") != "0.19.0":
        raise RuntimeError("The independently bound gguf wheel is required")
    qtype = GGMLQuantizationType[name]
    return (lambda array: quantize(array, qtype), lambda array: dequantize(array, qtype))


def check_known_block():
    # 32 numbers, a signed max of -8 -> scale +1, nibbles (0, 8).
    # Bytes use little-endian float16 scale, then low/high 16-value lanes.
    pack, unpack = codec("Q4_0")
    values = np.concatenate((np.full(16, -8, dtype=np.float32), np.zeros(16, dtype=np.float32)))
    encoded = pack(values)
    expected = bytes((0x00, 0x3c, *([0x80] * 16)))
    if encoded.tobytes() != expected or not np.array_equal(unpack(encoded), values):
        raise RuntimeError("Q4_0 upstream codec failed the fixed block roundtrip")
    return encoded.tobytes().hex()


def check_q5_0_block():
    pack, unpack = codec("Q5_0")
    values = np.concatenate((np.full(16, -16, dtype=np.float32), np.zeros(16, dtype=np.float32)))
    encoded = pack(values)
    expected = bytes((0x00, 0x3c, 0x00, 0x00, 0xff, 0xff, *([0] * 16)))
    if encoded.tobytes() != expected or not np.array_equal(unpack(encoded), values):
        raise RuntimeError("Q5_0 upstream codec failed the fixed block roundtrip")
    return encoded.tobytes().hex()

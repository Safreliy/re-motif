"""Lossless, data-only model files. No pickle, optimizer or search state.

One stream per library and per task. Lengths and unsigned values use ULEB128.
Tensors use row major little endian; no padding or storage alias assumptions.
"""
from collections.abc import Mapping
from struct import pack as encode, unpack as decode
import sys
import zlib

MAGIC = b"NM4\x01"
MAX_BYTES = 1 << 27
DTYPES = ("bool", "uint8", "int8", "int16", "int32", "int64", "float16",
          "bfloat16", "float32", "float64", "uint16", "uint32", "uint64")
SIZES = (1, 1, 1, 2, 4, 8, 2, 2, 4, 8, 2, 4, 8)


def _uint(i):
    if not 0 <= i < (1 << 70):
        raise ValueError("Integer outside NM4 range")
    while i >= 128:
        yield (i & 127) | 128
        i >>= 7
    yield i


def _put(buf, x):
    if x is None:
        buf.append(0)
    elif type(x) is bool:
        buf.append(1 + int(x))
    elif type(x) is int:
        buf.append(3 if x >= 0 else 4)
        buf.extend(_uint(abs(x)))
    elif type(x) is float:
        buf.append(5)
        buf.extend(encode("<d", x))
    elif type(x) in (str, bytes):
        buf.append(6 if type(x) is str else 7)
        s = x.encode() if type(x) is str else x
        buf.extend(_uint(len(s)))
        buf.extend(s)
    elif type(x) in (list, tuple):
        buf.append(8 if type(x) is list else 9)
        buf.extend(_uint(len(x)))
        for item in x:
            _put(buf, item)
    elif isinstance(x, Mapping):
        if any(type(k) not in (str, int) for k in x):
            raise TypeError("Only str/int keys")
        buf.append(10)
        buf.extend(_uint(len(x)))
        for key in sorted(x, key=lambda k: (type(k) is str, k)):
            _put(buf, key)
            _put(buf, x[key])
    else:
        if sys.byteorder != "little":
            raise ValueError("Requires little endian CPU")
        if type(x).__module__.split(".")[0] == "torch":
            import torch
            arr = x.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
            dtype = str(x.dtype).split(".")[-1]
            buf.append(11)
        else:
            import numpy as np
            if not isinstance(x, np.ndarray) or not x.dtype.isnative:
                raise TypeError(type(x))
            arr, dtype = x, x.dtype.name
            buf.append(12)
        buf.append(DTYPES.index(dtype))
        buf.extend(_uint(x.ndim))
        for size in x.shape:
            buf.extend(_uint(size))
        buf.extend(arr.tobytes())


def pack(state):
    """Return a complete compressed file; an absent library occupies zero bytes."""
    if state is None:
        return b""
    raw = bytearray()
    _put(raw, state)
    if len(raw) > MAX_BYTES:
        raise ValueError("Too large")
    return MAGIC + zlib.compress(raw, 9)


def unpack(data, *, numpy=False):
    """Use numpy=True for CPU readers of torch models (except bfloat16)."""
    if not data:
        return None
    if data[:4] != MAGIC or sys.byteorder != "little":
        raise ValueError("Unsupported codec or CPU")
    decoder = zlib.decompressobj()
    try:
        raw = decoder.decompress(data[4:], MAX_BYTES + 1)
    except zlib.error as exc:
        raise ValueError("Corrupt model") from exc
    if decoder.unused_data or not decoder.eof or len(raw) > MAX_BYTES:
        raise ValueError("Invalid compressed length")
    pos = 0

    def take(n):
        nonlocal pos
        pos += n
        if pos > len(raw):
            raise ValueError("Truncated model")
        return raw[pos-n:pos]

    def uint():
        result = 0
        for shift in range(0, 70, 7):
            b = take(1)[0]
            result |= (b & 127) << shift
            if b < 128:
                return result
        raise ValueError("Invalid ULEB128")

    def read(depth=0):
        if depth > 128:
            raise ValueError("Too many nested containers")
        t = take(1)[0]
        if t < 3:
            return (None, False, True)[t]
        if t < 5:
            return uint() * (1 if t == 3 else -1)
        if t == 5:
            return decode("<d", take(8))[0]
        if t < 8:
            val = take(uint())
            return val.decode() if t == 6 else val
        if t < 10:
            items = [read(depth+1) for _ in range(uint())]
            return items if t == 8 else tuple(items)
        if t == 10:
            obj = {}
            for _ in range(uint()):
                key = read(depth+1)
                if type(key) not in (str, int) or key in obj:
                    raise ValueError("Invalid key")
                obj[key] = read(depth+1)
            return obj
        if t not in (11, 12):
            raise ValueError("Invalid tag")
        idx, rank = take(1)[0], uint()
        if idx >= len(DTYPES) or rank > 32:
            raise ValueError("Invalid tensor metadata")
        shape = tuple(uint() for _ in range(rank))
        name, n = DTYPES[idx], SIZES[idx]
        for size in shape:
            if size > MAX_BYTES:
                raise ValueError("Invalid shape")
            n *= size
        val = take(n)
        if t == 12 or numpy:
            import numpy as np
            return np.frombuffer(val, dtype=name).reshape(shape).copy()
        import torch
        dtype = getattr(torch, name)
        if not n:
            return torch.empty(shape, dtype=dtype)
        return torch.frombuffer(bytearray(val), dtype=dtype).reshape(shape)

    state = read()
    if pos != len(raw):
        raise ValueError("Trailing data")
    return state


def cost(shared, task):
    """Total deployment bits for N equal-size tasks incl. one full shared model."""
    s, t = len(shared)*8, len(task)*8
    return dict(shared=s, task=t, **{f"n{n}": s+n*t for n in (1, 16, 100)})

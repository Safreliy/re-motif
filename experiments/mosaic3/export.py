"""Compact static Mosaic III networks. No training state or soft routes."""
from io import BytesIO
import struct
import numpy as np
if __package__:
    from .bits import count
else:
    from bits import count

HEADER = struct.Struct("<4s6H4B3f")
MAGIC = b"NM3\x01"
ROUTES = ("fixed", "learned", "random")


def floats(array, shape):
    a = np.asarray(array, dtype="<f4")
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError(f"Expected finite shape {shape}, got {a.shape}")
    return a.tobytes()


def addresses(array, shape, alphabet):
    a = np.asarray(array)
    if a.dtype.kind not in "iu" or a.shape != shape or a.min() < 0 or a.max() >= alphabet:
        raise ValueError(f"Invalid address array, expected {shape} with alphabet {alphabet}")
    n = (alphabet-1).bit_length()
    return np.packbits((a.astype(int).reshape(-1, 1) >> np.arange(n)) & 1, bitorder="little").tobytes()


def read_ids(buf, shape, alphabet):
    n = (alphabet-1).bit_length()
    size = int(np.prod(shape))*n
    b = np.frombuffer(buf.read((size+7)//8), dtype="u1")
    a = np.unpackbits(b, bitorder="little")
    if a.size < size or a[size:].any():
        raise ValueError("Invalid length or padding")
    result = a[:size].reshape((*shape, n)) @ (1 << np.arange(n))
    if result.max() >= alphabet:
        raise ValueError("Invalid code")
    return result


def fixed_head(w, c):
    groups = np.arange(w) % c
    return np.eye(c, dtype=np.float32)[groups]/np.sqrt(np.bincount(groups).astype(np.float32))


def common(d, tasks):
    w, l, c = (d[k] for k in ("W", "L", "C"))
    h, f, train = d["hier"], d.get("free", False), d["train_head"]
    k, m = 0 if f else d["K"], d["M"] if h else 0
    buf = BytesIO()
    buf.write(HEADER.pack(MAGIC, w, l, c, k, m, tasks, ROUTES.index(d["route"]), h, f, train,
                          127.5, -1., 0.))
    if k:
        buf.write(floats(d["bank"], (k, 2)))
    if h:
        buf.write(addresses(d["defs"], (m, 2, 2), k))
    return buf.getvalue()


def pack(models):
    """Models must actually share the complete frozen library and the input recipe."""
    t = len(models)
    sizes = count(models[0], t)
    shared = common(models[0], t)
    buf = BytesIO()
    buf.write(shared)
    for d in models:
        if common(d, t) != shared:
            raise ValueError("Incompatible library or configuration")
        w, l, c = (d[k] for k in ("W", "L", "C"))
        labels = d.get("class_ids", list(range(c)))
        if len(set(labels)) != c:
            raise ValueError("Duplicate labels")
        buf.write(addresses(labels, (c,), 256))
        if d["train_head"]:
            buf.write(floats(d["head"], (w, c)))
            buf.write(floats(d["bias"], (c,)))
        elif not np.allclose(fixed_head(w, c), d["head"]) or np.any(d["bias"]):
            raise ValueError("Unexpected fixed head")
        if d.get("free"):
            buf.write(floats(d["weights"], (l, w, 2, 2, 2)))
        elif d["hier"]:
            buf.write(addresses(d["indices"], (l, w), d["M"]))
        else:
            buf.write(addresses(d["indices"], (l, w, 2, 2), d["K"]))
        if d["route"] != "fixed":
            buf.write(addresses(d["routes"], (l, w), 4))
        elif np.any(d["routes"]):
            raise ValueError("Expected fixed wiring")
    if buf.tell()*8 != sizes["total"]:
        raise ValueError("Byte length disagrees with the budget")
    return buf.getvalue()


def unpack(payload):
    buf = BytesIO(payload)
    magic, w, l, c, k, m, t, r, h, f, train, scale, shift, reserved = HEADER.unpack(buf.read(32))
    if (magic != MAGIC or max(h, f, train) > 1 or r >= len(ROUTES)
            or (scale, shift, reserved) != (127.5, -1., 0.) or bool(k) == bool(f) or bool(m) != bool(h)):
        raise ValueError("Invalid header")
    base = dict(W=w, L=l, C=c, K=k, M=m, route=ROUTES[r], hier=bool(h), free=bool(f), train_head=bool(train))
    if len(payload)*8 != count(base, t)["total"]:
        raise ValueError("Wrong payload length")

    def read(shape):
        a = np.frombuffer(buf.read(int(np.prod(shape))*4), dtype="<f4").reshape(shape)
        if not np.isfinite(a).all():
            raise ValueError("Nonfinite weights")
        return a

    if k:
        base["bank"] = read((k, 2))
    if h:
        base["defs"] = read_ids(buf, (m, 2, 2), k)
    result = []
    for _ in range(t):
        d = base.copy()
        d["class_ids"] = read_ids(buf, (c,), 256)
        if len(set(d["class_ids"])) != c:
            raise ValueError("Duplicate labels")
        d["head"] = read((w, c)) if train else fixed_head(w, c)
        d["bias"] = read((c,)) if train else np.zeros(c, np.float32)
        if f:
            d["weights"] = read((l, w, 2, 2, 2))
        elif h:
            d["indices"] = read_ids(buf, (l, w), m)
        else:
            d["indices"] = read_ids(buf, (l, w, 2, 2), k)
        d["routes"] = read_ids(buf, (l, w), 4) if r else np.zeros((l, w), int)
        result.append(d)
    return result


def pool_grid(width):
    return {16:(4, 4), 32:(4, 8), 64:(8, 8), 128:(8, 16), 256:(16, 16)}[width]


def image_input(images, width):
    """Replicate adaptive_avg_pool2d with integer endpoints for uneven grids."""
    a = np.asarray(images, np.float32).mean(1)/127.5 - 1
    h, w = pool_grid(width)
    n, ih, iw = a.shape
    out = np.empty((n, h, w), np.float32)
    for i in range(h):
        for j in range(w):
            out[:, i, j] = a[:, i*ih//h:((i+1)*ih+h-1)//h,
                              j*iw//w:((j+1)*iw+w-1)//w].mean((1, 2))
    return out.reshape(n, width)


def compile_graph(d):
    """Rows indexed [layer, site, stage, output, input]."""
    w = d["W"]
    if d.get("free"):
        edges = np.asarray(d["weights"], np.float32)
    else:
        idx = np.asarray(d["indices"])
        if d["hier"]:
            idx = np.asarray(d["defs"])[idx]
        edges = np.asarray(d["bank"], np.float32)[idx]
    layers = []
    for i, (blocks, routes) in enumerate(zip(edges, d["routes"], strict=True)):
        step = 1 << (i % 4)
        offsets = np.array([step, 2 if step == 1 else 1, w//4+1, w//2+1])
        src = (np.arange(w) + offsets[routes]) % w
        layers.append((step, src, blocks[:, 0], blocks[:, 1]/np.sqrt(np.float32(2))))
    return layers, np.asarray(d["head"], np.float32), np.asarray(d["bias"], np.float32)


def predict(compiled, x, trace=None):
    """Sparse static path. Optional trace contains one batch per operation."""
    layers, head, bias = compiled
    x = np.asarray(x, dtype=np.float32)
    for step, src, first, second in layers:
        ports = np.stack([x, x[:, src]], axis=-1)
        mid = np.tanh(np.einsum("nwi,woi->nwo", ports, first))
        parts = np.einsum("nwi,woi->nwo", mid, second)
        x = np.tanh(parts[:, :, 0] + np.roll(parts[:, :, 1], step, axis=1))
        if trace is not None:
            trace.append(dict(ports=ports, mid=mid, parts=parts, out=x))
    return x @ head + bias

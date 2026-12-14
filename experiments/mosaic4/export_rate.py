"""Lossy local head coding at fixed, common storage caps. No refitting."""
import numpy as np
if __package__:
    from . import codec
else:
    import codec


def quantize(x, bits):
    """Symmetric signed quantization per class, exact FP32 bias."""
    if not 2 <= bits <= 15 or x.ndim != 2 or x.dtype != np.float32:
        raise ValueError("Expected a FP32 matrix and 2..15 bits")
    qmax = (1 << (bits-1))-1
    weights = x[:-1]
    scale = np.max(np.abs(weights),axis=0)/np.float32(qmax)
    scale[scale==0]=1
    codes = np.rint(weights/scale).clip(-qmax,qmax).astype(np.int32)
    shifts = np.arange(bits,dtype=np.int32)
    packed = np.packbits(((codes.reshape(-1,1)>>shifts)&1).astype(np.uint8),bitorder="little")
    return dict(bits=bits,scale=scale,bias=x[-1],packed=packed.tobytes())


def dequantize(q):
    bits,scale,bias = q["bits"],q["scale"],q["bias"]
    if not 2 <= bits <= 15 or scale.ndim != 1 or scale.shape != bias.shape:
        raise ValueError("Invalid head")
    raw = np.frombuffer(q["packed"],dtype=np.uint8)
    if len(raw)*8 != 192*len(scale)*bits:
        raise ValueError("Wrong byte count")
    shifts = np.arange(bits,dtype=np.int32)
    words = np.unpackbits(raw,bitorder="little").reshape(-1,bits)
    codes = (words.astype(np.int32)<<shifts).sum(1,dtype=np.int32)
    sign = 1 << (bits-1)
    signed = ((codes^sign)-sign).reshape(192,-1)
    return np.vstack([signed.astype(np.float32)*scale,bias])


def versions(task):
    """In decreasing nominal precision. Selection is independent of predictions."""
    obj = codec.unpack(task,numpy=True)
    head = obj.pop("head")
    if head.shape[0] != 193 or not np.isfinite(head).all():
        raise ValueError("Expected 192 pooled features and finite weights")
    yield 32,task
    half=head.astype(np.float16)
    if np.isfinite(half).all():
        yield 16,codec.pack(dict(obj,head=half))
    for bits in range(15,1,-1):
        yield bits,codec.pack(dict(obj,qhead=quantize(head,bits)))


def select(pair, budgets, n=16):
    """All budgets in bytes per task. No validation or test labels enter selection."""
    shared,task = pair
    result = {}
    for bits,data in versions(task):
        for cap in budgets:
            if cap not in result and len(shared)+n*len(data) <= n*cap:
                result[cap] = (bits,(shared,data))
        if len(result)==len(budgets):
            break
    return result

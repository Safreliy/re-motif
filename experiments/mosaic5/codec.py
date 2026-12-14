"""Mosaic V hard inference archive. Bank + task, lossless FP32. No executable pickle."""
import hashlib
import struct
import zlib
import numpy as np
import torch
from model import Mosaic, BASE, LIMIT

BANK = struct.Struct("<4sHBB")
TASK = struct.Struct("<4sB16s")
GAINS = (1., -1., .25, -.25, .5, -.5, .75, -.75)


def check(condition):
    if not condition:
        raise ValueError("invalid Mosaic V hard archive")


def bits(n, width):
    check(0 <= n < 1 << width)
    return format(n, f"0{width}b")


def pack(s):
    return np.packbits(np.frombuffer(s.encode(), dtype="u1") - 48).tobytes()


def definitions(defs):
    buf = ""
    count = BASE
    for d in defs:
        buf += bits(len(d)-1, 1)
        for port in d:
            check(len(port) == 2)
            for source, binding, gain in port:
                check(0 <= source < count and len(binding) == 9 and all(0 <= v < 9 for v in binding))
                buf += bits(source,5) + "".join(bits(v,4) for v in binding) + bits(GAINS.index(gain),3)
        count += len(d)
    check(count <= LIMIT)
    return pack(buf), count


def read_defs(raw, n):
    data = np.unpackbits(np.frombuffer(raw[:11*(LIMIT-BASE)+2],dtype="u1"))
    pos = 0

    def read(k):
        nonlocal pos
        check(pos+k <= len(data))
        value = 0
        for v in data[pos:pos+k]:
            value = 2*value+int(v)
        pos += k
        return value

    defs = []
    for _ in range(n):
        defs.append([[[read(5), [read(4) for _ in range(9)], GAINS[read(3)]]
                      for _ in range(2)] for _ in range(1+read(1))])
    canonical, count = definitions(defs)
    check(raw.startswith(canonical))
    return defs, count, len(canonical)


def tensors(module):
    for key, tensor in module.state_dict().items():
        if not key.endswith("num_batches_tracked"):
            check(tensor.dtype == torch.float32)
            yield tensor


def floats(module):
    return b"".join(t.cpu().numpy().astype("<f4",copy=False).tobytes() for t in tensors(module))


def restore(module, raw):
    values = np.frombuffer(raw,dtype="<f4")
    check(np.isfinite(values).all())
    pos = 0
    for t in tensors(module):
        num = t.numel()
        check(pos+num <= values.size)
        t.copy_(torch.from_numpy(values[pos:pos+num].astype("f4")).view_as(t))
        pos += num
    check(pos == values.size)


def digest(raw):
    return hashlib.sha256(raw).digest()[:16]


def encode(m, *, private_taps=False):
    spec = m.hard_map()
    check(m.tasks == 1 and m.width <= 1024)
    flags = int(m.spatial) + 2*int(m.growth) + 4*int(m.skip) + 8*int(m.unit) + 16*int(getattr(m,'pyramid',False))
    if hasattr(m.bank,"leaf"):
        flags |= 32
    defs, count = definitions(spec["defs"])
    values = floats(m.bank)
    personal = b""
    if private_taps:
        check(not (flags & 32) and next(iter(m.bank.state_dict())) == "taps")
        flags |= 64
        personal, values = values[:BASE*9*4], values[BASE*9*4:]
    bank = BANK.pack(b"MB51",m.width,flags,len(spec["defs"])) + defs + values
    ids = np.asarray(spec["ids"]).reshape(-1)
    check(ids.min() >= 0 and ids.max() < count)
    shifts = np.arange((count-1).bit_length()-1,-1,-1)
    routes = np.packbits((ids[:,None] >> shifts) & 1).tobytes()
    task = TASK.pack(b"MT51",m.head.out_features,digest(bank)) + routes + floats(m.head) + personal
    return bank, task


@torch.no_grad()
def decode(bank, task):
    check(len(bank) >= BANK.size and len(task) >= TASK.size)
    bm, width, flags, n = BANK.unpack_from(bank)
    tm, classes, signature = TASK.unpack_from(task)
    check(bm == b"MB51" and tm == b"MT51" and digest(bank) == signature)
    check(0 < width <= 1024 and flags <= 95 and classes > 0 and n <= LIMIT-BASE)
    defs, count, size = read_defs(bank[BANK.size:],n)
    with torch.random.fork_rng(devices=[]):
        m = Mosaic(classes=classes,width=width,spatial=bool(flags & 1),growth=bool(flags & 2),skip=bool(flags & 4),unit=bool(flags & 8),
                   **({"pyramid":True} if flags & 16 else {}))
    shape = m.routes.shape[:-1]
    k = (count-1).bit_length()
    end = TASK.size + (shape.numel()*k+7)//8
    raw = np.unpackbits(np.frombuffer(task[TASK.size:end],dtype="u1"))
    check(len(task) >= end and not raw[shape.numel()*k:].any())
    ids = raw[:shape.numel()*k].reshape(-1,k) @ (1 << np.arange(k-1,-1,-1))
    m.set_map(dict(m.hard_map(),defs=defs,ids=ids.reshape(shape).tolist()))
    if flags & 32:
        from model_controls import free
        m=free(m)
    values = bank[BANK.size+size:]
    if flags & 64:
        values = task[-BASE*9*4:] + values
        task = task[:-BASE*9*4]
    restore(m.bank,values)
    restore(m.head,task[end:])
    return m.requires_grad_(False).eval()


def budget(bank, task):
    _, _, _, n = BANK.unpack_from(bank)
    _, classes, _ = TASK.unpack_from(task)
    _, _, size = read_defs(bank[BANK.size:],n)
    width = BANK.unpack_from(bank)[1]
    head = 32*(4*width+1)*classes
    b, t = 8*len(bank), 8*len(task)
    private_bank = bool(BANK.unpack_from(bank)[2] & 32)
    private_weights = BASE*9*32 if BANK.unpack_from(bank)[2] & 64 else 0
    bz, tz = 8*len(zlib.compress(bank,9)), 8*len(zlib.compress(task,9))
    return dict(bank=b, task=t, bank_header=BANK.size*8, task_header=TASK.size*8,
                defs=8*size, weights=b-8*(BANK.size+size), head=head,
                routes=t-head-8*TASK.size-private_weights, zlib_bank=bz, zlib_task=tz,
                **({"private_weights":private_weights} if private_weights else {}),
                total={str(i):t+b/(1 if private_bank else i) for i in (1,16,100)},
                zlib_total={str(i):tz+bz/(1 if private_bank else i) for i in (1,16,100)})


def from_checkpoint(path):
    d = torch.load(path, map_location="cpu", weights_only=True)
    m = Mosaic(**d["config"]).set_map(d["hard"])
    if "bank.leaf" in d["state"]:
        from model_controls import free
        m=free(m)
    m.load_state_dict(d["state"])
    check(m.hard_map() == dict({"skip":False,"unit":False}, **d["hard"]))
    return m.eval()

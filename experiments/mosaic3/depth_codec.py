"""Pack an exact 4-task CPU hierarchy bundle. Inference needs no torch or training state."""
import argparse
import gzip
import json
from pathlib import Path
import struct
import zlib

import numpy as np

if __package__:
    from . import data
else:
    import data


HEADER = struct.Struct("<4s4B8H2I")
assert HEADER.size==32


def pack(doc,model,classes):
    level,mixed,lib = doc["level"],doc["mixed"],doc["library"]
    shape = (64,2,16,32,64,5,4,4)
    payload = bytearray()

    def floats(arr):
        x = np.asarray(arr,dtype="<f4")
        if not np.isfinite(x).all():
            raise ValueError("nonfinite coefficient")
        payload.extend(x.tobytes())

    def addresses(arr,n):
        x = np.asarray(arr)
        if x.dtype.kind not in "iu" or x.min()<0 or x.max()>=2**n or x.size*n%8:
            raise ValueError("invalid address")
        bits = (x.reshape(-1,1) >> np.arange(n)) & 1
        payload.extend(np.packbits(bits,bitorder="little").tobytes())

    floats(lib["bank"])
    if level>=2:
        addresses(lib["defs"],4)
        if mixed:
            addresses(lib["width"],1)
    if level==3:
        addresses(lib["pairs"],5)
    for i in range(4):
        addresses(classes[i],8)
        floats(model["head"][i])
        floats(model["bias"][i])
        addresses(model["routes"][i],2)
        addresses(model["indices"][i],(4,5,6)[level-1])
        if level==1 and mixed:
            addresses(model["width"][i],1)
    header = HEADER.pack(b"M3DP",1,level,mixed,1,*shape,len(payload),zlib.crc32(payload))
    binary = header+payload
    expected = sum(doc["bits"]["shared"].values())+4*sum(doc["bits"]["task"].values())
    if len(binary)*8!=expected:
        raise ValueError("price mismatch")
    return binary


def unpack(binary):
    if len(binary)<HEADER.size:
        raise ValueError("missing header")
    magic,version,level,mixed,transform,*rest = HEADER.unpack_from(binary)
    payload = memoryview(binary)[HEADER.size:]
    if (magic!=b"M3DP" or version!=1 or level not in (1,2,3) or mixed not in (0,1)
            or transform!=1 or rest[:8]!=[64,2,16,32,64,5,4,4]
            or len(payload)!=rest[-2] or zlib.crc32(payload)!=rest[-1]):
        raise ValueError("invalid bundle")
    pos = 0

    def take(n):
        nonlocal pos
        pos += n
        if pos>len(payload):
            raise ValueError("truncated array")
        return payload[pos-n:pos]

    def floats(*shape):
        arr = np.frombuffer(take(4*int(np.prod(shape))),dtype="<f4")
        if not np.isfinite(arr).all():
            raise ValueError("nonfinite coefficient")
        return arr.reshape(shape).tolist()

    def addresses(n,*shape):
        bits = np.unpackbits(np.frombuffer(take(n*int(np.prod(shape))//8),dtype="u1"),bitorder="little")
        return (bits.reshape(-1,n) @ (1<<np.arange(n))).reshape(shape).tolist()

    lib = dict(bank=floats(16,2))
    if level>=2:
        lib["defs"] = addresses(4,32,2,2)
        if mixed:
            lib["width"] = addresses(1,32)
    if level==3:
        lib["pairs"] = addresses(5,64,2)
    model = dict(head=[],bias=[],routes=[],indices=[],width=[] if level==1 and mixed else None)
    classes = []
    for _ in range(4):
        classes.append(addresses(8,5))
        model["head"].append(floats(64,5))
        model["bias"].append(floats(5))
        model["routes"].append(addresses(2,2,64))
        shape = [(2,64,2,2,2),(2,64,2),(2,64)][level-1]
        model["indices"].append(addresses((4,5,6)[level-1],*shape))
        if level==1 and mixed:
            model["width"].append(addresses(1,2,64,2))
    if pos!=len(payload):
        raise ValueError("unexpected bytes")
    return dict(library=lib,level=level,mixed=bool(mixed)),model,classes


def verify(doc,model,classes):
    binary = pack(doc,model,classes)
    desc,decoded,labels = unpack(binary)
    assert desc=={k:doc[k] for k in desc}
    assert decoded=={k:model[k] for k in decoded}
    assert labels==classes
    return binary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root")
    parser.add_argument("models",type=Path)
    parser.add_argument("out",type=Path)
    args = parser.parse_args()
    classes = [list(data.classes(args.root,"cifar",k)) for k in range(16,20)]
    args.out.mkdir(exist_ok=True,parents=True)
    count = 0
    for path in sorted(args.models.glob("cpu-*.json.gz")):
        doc = json.loads(gzip.decompress(path.read_bytes()))
        for row in doc["transfer"]:
            binary = verify(doc,row["model"],classes)
            count += 1
            if doc["seed"]==200 and row["rep"]==0:
                dst = args.out/(path.name.split(".")[0]+".m3dp")
                dst.write_bytes(binary)
                print(dst,len(binary))
    print("verified",count,"four-task bundles")


if __name__=="__main__":
    main()

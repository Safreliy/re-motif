"""Exploratory standalone lossless representation for NM3 main CIFAR20 packets.

No model fitting, labels, queries or side statistics. See a8d89b9 for the plan.
"""
import argparse
from bisect import bisect_right
from collections import Counter
import hashlib
from io import BytesIO
import json
from pathlib import Path
from struct import Struct

import numpy as np


HEADER = Struct("<4s6H4B3f")
RAW, CODED = b"NM3\x01", b"NM3E"
MAX = (1 << 32) - 1
HALF = 1 << 31
Q = HALF//2


def context(mode,i,prev,flat):
    if mode == 1:
        return 0
    if mode == 2:
        return i//(256 if flat else 64)
    if mode == 3:
        return prev
    if flat and mode == 4:
        return (i//2)%2
    if flat and mode == 5:
        stage = (i//2)%2
        return (stage,prev if i%2 else -1)
    raise ValueError("invalid context")


def arithmetic(symbols,alphabet,flat,mode):
    """Inclusive integer arithmetic encoder. Frequency tables store cumulative counts."""
    bits = []
    pending = 0
    lo,hi = 0,MAX
    tables = {}
    prev = -1
    for i,s in enumerate(symbols):
        key = context(mode,i,prev,flat)
        if key not in tables:
            tables[key] = list(range(alphabet+1))
        c = tables[key]
        r = hi-lo+1
        hi = lo+r*c[s+1]//c[-1]-1
        lo = lo+r*c[s]//c[-1]
        for j in range(s+1,alphabet+1):
            c[j] += 2
        prev = s
        while True:
            if hi < HALF:
                offset = 0
            elif lo >= HALF:
                offset = HALF
            elif lo >= Q and hi < 3*Q:
                offset = Q
            else:
                break
            if offset == Q:
                pending += 1
            else:
                bit = int(offset == HALF)
                bits.append(bit)
                bits.extend([1-bit]*pending)
                pending = 0
            lo = 2*(lo-offset)
            hi = 2*(hi-offset)+1
    last = int(lo>=Q)
    bits.append(last)
    bits.extend([1-last]*(pending+1))
    return np.packbits(np.asarray(bits,dtype=np.uint8)).tobytes()


def inverse(buf,n,alphabet,flat,mode):
    """Read only this stream. Never read a bit of another stream as lookahead."""
    bits = iter(np.unpackbits(np.frombuffer(buf,dtype=np.uint8)).tolist())
    value = 0
    for _ in range(32):
        value = 2*value + next(bits,0)
    lo,hi = 0,MAX
    tables = {}
    prev = -1
    result = []
    for i in range(n):
        key = context(mode,i,prev,flat)
        if key not in tables:
            tables[key] = list(range(alphabet+1))
        c = tables[key]
        r = hi-lo+1
        freq = ((value-lo+1)*c[-1]-1)//r
        s = bisect_right(c,freq)-1
        result.append(s)
        hi = lo+r*c[s+1]//c[-1]-1
        lo = lo+r*c[s]//c[-1]
        for j in range(s+1,alphabet+1):
            c[j] += 2
        prev = s
        while True:
            if hi < HALF:
                offset = 0
            elif lo >= HALF:
                offset = HALF
            elif lo >= Q and hi < 3*Q:
                offset = Q
            else:
                break
            lo = 2*(lo-offset)
            hi = 2*(hi-offset)+1
            value = 2*(value-offset)+next(bits,0)
    return result


def exact(src,n):
    block = src.read(n)
    if len(block)!=n:
        raise ValueError("truncated stream")
    return block


def compress_stream(block,alphabet,flat):
    width = (alphabet-1).bit_length()
    b = np.unpackbits(np.frombuffer(block,dtype=np.uint8),bitorder="little")
    symbols = (b.reshape(-1,width) @ (1<<np.arange(width))).tolist()
    best = b"\x00"+block
    sizes = [len(best)]
    for mode in range(1,6 if flat else 4):
        payload = arithmetic(symbols,alphabet,flat,mode)
        size = len(payload)+3
        sizes.append(size)
        if size < len(best):
            best = bytes([mode])+len(payload).to_bytes(2,"little")+payload
    return best,dict(mode=best[0],raw=len(block),stored=len(best),candidates=sizes)


def decompress_stream(src,n,alphabet,flat):
    mode = exact(src,1)[0]
    width = (alphabet-1).bit_length()
    if not mode:
        return exact(src,n*width//8)
    size = int.from_bytes(exact(src,2),"little")
    if size == 0 or size+3 >= 1+n*width//8:
        raise ValueError("invalid compressed length")
    payload = exact(src,size)
    symbols = inverse(payload,n,alphabet,flat,mode)
    if arithmetic(symbols,alphabet,flat,mode) != payload:
        raise ValueError("noncanonical termination")
    unpacked = (np.asarray(symbols)[:,None] >> np.arange(width)) & 1
    return np.packbits(unpacked,bitorder="little").tobytes()


def transcode(packet,decode=False):
    src = BytesIO(packet)
    header = exact(src,HEADER.size)
    magic,w,l,c,k,m,t,r,h,f,train,*_ = HEADER.unpack(header)
    if (magic!=(CODED if decode else RAW) or t<1 or r not in (0,1) or h not in (0,1)
            or (w,l,c,k,m,f,train)!=(64,8,5,16,8*h,0,1)):
        raise ValueError("expected a standard main NM3 or NM3E packet")
    lib = 8*k+2*m
    opaque = c+4*(w+1)*c
    out = BytesIO()
    out.write((RAW if decode else CODED) + header[4:] + exact(src,lib))
    streams = [("indices",512 if h else 2048,m if h else k,not h)]
    if r:
        streams.append(("routes",512,4,False))
    rows = []
    for _ in range(t):
        out.write(exact(src,opaque))
        record = dict(shared=lib+32,prefix=opaque,method=("h" if h else "f")+("l" if r else "f"))
        for name,n,alphabet,flat in streams:
            if decode:
                block = decompress_stream(src,n,alphabet,flat)
            else:
                length = n*(alphabet-1).bit_length()//8
                block,record[name] = compress_stream(exact(src,length),alphabet,flat)
            out.write(block)
        rows.append(record)
    if src.read(1):
        raise ValueError("extra packet bytes")
    return out.getvalue(),rows


def roundtrip(packet):
    coded,stats = transcode(packet)
    recovered,_ = transcode(coded,True)
    if packet != recovered:
        raise ValueError("byte mismatch")
    sha = lambda b: hashlib.sha256(b).hexdigest()
    return dict(before=sha(packet),encoded=sha(coded),after=sha(recovered),
                raw=len(packet),stored=len(coded),maps=stats)


def compare(rows):
    def sizes(raw,stored):
        return dict(raw_bits=8*raw,stored_bits=8*stored,saving_pct=100*(raw-stored)/raw)
    result = {}
    for method in ("ff","fl","hf","hl"):
        group = [r for r in rows if r["method"]==method]
        assert len(group)==400
        info = {}
        common = group[0]["shared"]
        assert all(r["shared"] == common for r in group)
        raw = stored = group[0]["prefix"]
        for field in ("indices","routes"):
            if field not in group[0]:
                continue
            streams = [r[field] for r in group]
            freq = Counter(x["mode"] for x in streams)
            n = len(streams)
            a = sum(x["raw"] for x in streams)/n
            b = sum(x["stored"] for x in streams)/n
            raw += a
            stored += b
            info[field] = dict(**sizes(a,b),modes=dict(sorted(freq.items())),fallback_pct=100*freq[0]/n)
        info["complete"] = {tasks:sizes(common+tasks*raw,common+tasks*stored) for tasks in (1,16,100)}
        info["common_bits"] = 8*common
        result[method] = info
    return result


def run(folder,out):
    import gzip
    records = {}
    manifest = folder/"SHA256SUMS"
    expected = {Path(name).name:sha for sha,name in
                (line.split() for line in manifest.read_text().splitlines())} if manifest.exists() else {}
    for name in sorted(folder.glob("*.nm3")):
        record = roundtrip(name.read_bytes())
        if expected and record["before"] != expected[name.name]:
            raise ValueError(name.name)
        assert len(record["maps"]) == 1
        records[name.name] = record
    requested = {f"main_cifar_{m}_{s}_20_{r}_{t}.nm3" for m in ("ff","fl","hf","hl")
                 for s in range(200,220) for r in range(5) for t in range(16,20)}
    if set(records)!=requested:
        raise ValueError("expected all 1600 main cards")
    out.mkdir(exist_ok=True,parents=True)
    summary = compare([r["maps"][0] for r in records.values()])
    payload = json.dumps(records,separators=(",",":")).encode()
    (out/"records.json.gz").write_bytes(gzip.compress(payload,mtime=0))
    (out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder",type=Path)
    cli.add_argument("--out",type=Path,default=Path("docs/mosaic3/entropy"))
    args = cli.parse_args()
    run(args.folder,args.out)

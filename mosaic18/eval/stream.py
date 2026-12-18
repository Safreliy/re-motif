"""Framed binary checkpoint transport for authorized local archives."""
import argparse
import hashlib
import io
from pathlib import Path
import shutil
import struct
import sys

LIMIT = 384 << 20


def send(paths, out):
    for path in paths:
        size = path.stat().st_size
        if not 0 < size <= LIMIT:
            raise ValueError('checkpoint size')
        out.write(struct.pack('<Q', size))
        with path.open('rb') as f:
            shutil.copyfileobj(f, out, length=1 << 20)
    out.flush()


def receive(source, names, models):
    weights = {}
    for name in names:
        header = source.read(8)
        if len(header) != 8:
            raise EOFError(name+' missing header')
        left, = struct.unpack('<Q', header)
        if not 0 < left <= LIMIT:
            raise ValueError(name+' checkpoint size')
        buf = io.BytesIO()
        sha = hashlib.sha256()
        while left:
            chunk = source.read(min(left, 1 << 20))
            if not chunk:
                raise EOFError(name+' truncated')
            buf.write(chunk)
            sha.update(chunk)
            left -= len(chunk)
        if sha.hexdigest() != models[name]['sha256']:
            raise ValueError(name+' stream SHA256')
        buf.seek(0)
        weights[name] = buf
    return weights


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('paths', type=Path, nargs='+')
    if sys.stdout.isatty():
        p.error('pipe stdout into the binary transport')
    send(p.parse_args().paths, sys.stdout.buffer)

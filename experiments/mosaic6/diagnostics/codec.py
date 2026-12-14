"""Lossless standalone Mosaic VI inference archive. No pickle or model import to read."""
from base64 import b64encode
import hashlib
import json
import math
import struct
import zlib

import numpy as np

MAGIC = b'MVI1'
HEADER = struct.Struct('<4sII32s')
MAX_SIZE = 2 << 20
DTYPES = ('<f4', '<f8', '<i8', '<i4', '|u1', '|b1')


def encode(payload):
    """Accept model.export() or decode(blob). Preserve task insertion order."""
    meta = {k: v for k,v in payload.items() if k != 'state'}
    meta['tasks'] = list(payload['tasks'].items())
    tensors = dict(payload['state'])
    if any(key.startswith('@') for key in tensors):
        raise ValueError('reserved key')
    if 'versions' in payload:
        meta['versions'] = {}
        for task, version in payload['versions'].items():
            if ':' in task or task not in payload['tasks']:
                raise ValueError('unknown version owner')
            meta['versions'][task] = {k:v for k,v in version.items() if k!='state'}
            for name,v in version['state'].items():
                tensors[f'@{task}:{name}'] = v
    table, body = [], bytearray()
    for key, tensor in sorted(tensors.items()):
        if hasattr(tensor,'detach'):
            tensor = tensor.detach().cpu().numpy()
        a = np.asarray(tensor)
        if a.dtype.str not in DTYPES or not np.isfinite(a).all():
            raise ValueError(f'invalid model tensor {key}')
        table.append([key,a.dtype.str,list(a.shape)])
        body.extend(a.tobytes(order='C'))
    manifest = json.dumps([meta,table], sort_keys=True, separators=(',',':'),
                          allow_nan=False).encode('ascii')
    raw = manifest+body
    prefix = HEADER.pack(MAGIC,len(manifest),len(raw),hashlib.sha256(raw).digest())
    blob = prefix+zlib.compress(raw,6)
    if max(len(blob), len(raw)+len(prefix)) > MAX_SIZE:
        raise ValueError('VI archive over budget')
    return blob


def decode(blob):
    if not HEADER.size < len(blob) <= MAX_SIZE:
        raise ValueError('bad size')
    magic, n, size, digest = HEADER.unpack_from(blob)
    if magic != MAGIC or not 0 < n < size <= MAX_SIZE-HEADER.size:
        raise ValueError('invalid VI archive')
    dec = zlib.decompressobj()
    try:
        raw = dec.decompress(blob[HEADER.size:],size+1)
    except zlib.error as e:
        raise ValueError('invalid deflate stream') from e
    if (len(raw)!=size or not dec.eof or dec.unused_data or
            hashlib.sha256(raw).digest()!=digest):
        raise ValueError('corrupt VI archive')
    meta, table = json.loads(raw[:n])
    tasks = dict(meta['tasks'])
    if len(tasks)!=len(meta['tasks']):
        raise ValueError('duplicate task')
    meta['tasks'] = tasks
    state = {}
    for key, dtype, shape in table:
        if (key in state or dtype not in DTYPES or len(shape)>8 or
                not all(type(i) is int and 0<i<=MAX_SIZE for i in shape)):
            raise ValueError('invalid tensor description')
        length = math.prod(shape)*np.dtype(dtype).itemsize
        if length > size-n:
            raise ValueError('bad dimensions')
        a = np.frombuffer(raw,dtype=dtype,count=math.prod(shape),offset=n)
        if not np.isfinite(a).all():
            raise ValueError('non-finite model tensor')
        state[key] = a.reshape(shape).copy()
        n += length
    if n!=size:
        raise ValueError('unclaimed tensor bytes')
    for record in meta.get('versions',{}).values():
        record['state'] = {}
    for key in list(state):
        if key.startswith('@'):
            task,name = key[1:].split(':',1)
            meta['versions'][task]['state'][name] = state.pop(key)
    meta['state'] = state
    return meta


def restore(blob, model_restore):
    """Convert to a fresh torch model using the caller's version of model.restore."""
    import torch
    payload = decode(blob)
    payload['state'] = {k:torch.from_numpy(v) for k,v in payload['state'].items()}
    for version in payload.get('versions',{}).values():
        version['state'] = {k:torch.from_numpy(v) for k,v in version['state'].items()}
    return model_restore(payload).eval()


def browser(blob, task=None):
    payload = decode(blob)
    versions = payload.pop('versions',{})
    if task in versions:
        payload['state'].update(versions[task]['state'])
        payload['version'] = versions[task]['mode']
    payload['state'] = {
        k: b64encode(a.tobytes()).decode('ascii') for k,a in payload['state'].items()
        if a.dtype.str == '<f4'
    }
    payload['sha256'] = hashlib.sha256(blob).hexdigest()
    return payload


def memory(blob):
    """Count complete deployed state, including all heads and BN buffers."""
    p = decode(blob)
    head = bn = shared = 0
    for k,v in p['state'].items():
        if k.startswith('heads.'):
            head += v.nbytes
        elif k.endswith(('.running_var', '.running_mean', '.num_batches_tracked')):
            bn += v.nbytes
        else:
            shared += v.nbytes
    versions = sum(v.nbytes for r in p.get('versions',{}).values() for v in r['state'].values())
    raw = HEADER.unpack_from(blob)[2]+HEADER.size
    return dict(archive=len(blob), raw=raw, shared=shared, task_heads=head, bn_buffers=bn,
                versions=versions, metadata=raw-shared-head-bn-versions, addresses=sum(len(t['map']) for t in p['tasks'].values()))

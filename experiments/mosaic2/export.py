"""Package actual hard maps, preserving graph coordinates and reference vectors.

NM2 header: magic, uint32 compressed metadata size, metadata, FP32 bank, packed
addresses LSB first. Graph metadata is explicit for inference without PyTorch.
"""
import json
import struct
import zlib
from pathlib import Path

from .verify_models import decode, require, verify, MODELS

HEADER = struct.Struct('<4sI')


def pack(m):
    verify(m)
    data = {k: m[k] for k in ('config','graph','meta','x','y','pred')}
    bank, ids = m['bank'], m['indices']
    k, d = len(bank), len(bank[0])
    data['shape'] = [k,d,len(ids)]
    info = zlib.compress(json.dumps(data, separators=(',',':'), allow_nan=False,
                                   sort_keys=True).encode(), 9)
    raw = HEADER.pack(b'NM2\0', len(info)) + info
    raw += struct.pack(f'<{k*d}f', *(v for row in bank for v in row))
    value = bits = 0
    for a,n in zip(ids, widths(data), strict=True):
        require(0 <= a < (1<<n), 'Address exceeds capacity')
        value |= a<<bits
        bits += n
    require(bits == data['meta']['map_bits'], 'Map cost')
    require(k*d*32 == data['meta']['bank_bits'], 'Bank cost')
    return raw + value.to_bytes((bits+7)//8,'little')


def widths(data):
    k, _, n = data['shape']
    patches = len(data['graph']['slots'])//8 if data['config']['address']=='patch' else 0
    return [(k-1).bit_length()]*(n-patches)+[3]*patches


def unpack(raw):
    magic, n = HEADER.unpack_from(raw)
    require(magic==b'NM2\0', 'Format')
    end = HEADER.size+n
    m = json.loads(zlib.decompress(raw[HEADER.size:end]))
    k,d,_ = m['shape']
    values = struct.unpack_from(f'<{k*d}f',raw,end)
    m['bank'] = [list(values[i:i+d]) for i in range(0,k*d,d)]
    payload = raw[end+k*d*4:]
    sizes = widths(m)
    require(len(payload)==(sum(sizes)+7)//8, 'Incorrect map size')
    packed = int.from_bytes(payload,'little')
    m['indices'] = []
    for width in sizes:
        m['indices'].append(packed & ((1<<width)-1))
        packed >>= width
    require(not packed, 'Nonzero padding')
    del m['shape']
    return m


def web_model(m):
    r = m['meta']
    label = (f"{r['geometry']} · {r['address']} K{r['k']} · {r['W']}×{r['L']} · "
             f"{r['program_id']} · seed {r['bank_seed']} · ×{r['scale']}")
    indices = m['indices']
    if m['config']['address'] == 'patch':
        indices = indices[:-(len(m['graph']['slots'])//8)]
    return dict(label=label, layers=decode(m), indices=indices,
                **{k:m[k] for k in ('bank','x','y','pred')})


def build(root=MODELS.parent):
    chosen = {}
    for path in sorted((root/'raw').glob('*/metrics.jsonl')):
        for row in map(json.loads, path.read_text().splitlines()):
            if not row.get('model') or row['method']!='transfer':
                continue
            key = tuple(row[k] for k in ('geometry','address','k','W','L','family'))
            rank = (row['phase']!='test',row['scale']!=1,row['bank_seed'],row['program_id'])
            if key not in chosen or rank < chosen[key][0]:
                chosen[key] = (rank,row)
    require(chosen,'No model files referenced')
    folder = root/'models'
    folder.mkdir(exist_ok=True)
    for key,(_,row) in sorted(chosen.items()):
        m = json.loads((root/row['model']).read_text())
        for field in ('program_id','map_seed','bank_seed','split_hash','nmse'):
            require(m['meta'][field]==row[field],f'Inconsistent metadata {field}')
        raw = pack(m)
        restored = unpack(raw)
        require(all(restored[k]==m[k] for k in restored),'Round-trip failed')
        verify(restored, full=True)
        name = '-'.join(map(str,key))+'.nm2'
        (folder/name).write_bytes(raw)
    print(f'Wrote {len(chosen)} verified exports to {folder}')


if __name__=='__main__':
    build()

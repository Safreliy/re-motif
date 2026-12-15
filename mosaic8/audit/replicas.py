"""Compare legacy torch.save artifacts without loading executable pickle objects.

Only the three storage types used in this experiment are recognized. Replace
process-local storage keys in the opcode stream by their first-use order and
compare backing buffers byte-for-byte in that order.
"""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import pickletools
import tarfile

from .bank import read
from .paired import digest, unique, rows
from .domains import check


def canonical(raw):
    f = io.BytesIO(raw)
    parts = [[(op.name, arg) for op, arg, _ in pickletools.genops(f)] for _ in range(5)]
    meta, directory = parts[3:]
    keys = [v for t,v in directory if t=='BINUNICODE']
    sizes = {'torch HalfStorage': 2, 'torch ShortStorage': 2, 'torch ByteStorage': 1}
    memo, order, types = {}, {}, {}
    for i,(tag,value) in enumerate(meta):
        if tag in ('BINPUT', 'LONG_BINPUT'):
            memo[value] = meta[i-1]
        if tag != 'BINUNICODE' or value not in keys:
            continue
        kind, storage = meta[i-1]
        if kind in ('BINPUT','LONG_BINPUT','BINGET','LONG_BINGET'):
            kind, storage = memo[storage]
        if kind != 'GLOBAL' or storage not in sizes:
            raise ValueError('unsupported storage')
        types[value] = sizes[storage]
        order.setdefault(value, len(order))
        meta[i] = ('buffer',order[value])
    if sorted(order)!=sorted(keys):
        raise ValueError('inconsistent directory')
    blobs = [None]*len(keys)
    for key in keys:
        count = int.from_bytes(f.read(8),'little')
        n = count*types[key]
        if n > len(raw):
            raise ValueError('unexpected size')
        block = f.read(n)
        if len(block)!=n:
            raise ValueError('truncated data')
        blobs[order[key]]=block
    if f.read(1):
        raise ValueError('trailing data')
    return parts[:4], blobs


def inspect(root, catalog, data):
    source = {r['map_path']:r for r in csv.DictReader((catalog/'training_dev.csv').open(encoding='utf8'))}
    targets, result = {}, {}
    for folder in sorted(root.glob('*/replay.json')):
        verified = read(folder)
        if not verified['inputs_identical'] or not verified['same_revision']:
            raise ValueError('changed inputs')
        for key in verified['checks']:
            name = f'ce/{folder.parent.name}/{key}.pt'
            ref = source[name]
            if verified['reference_sha256'] != ref['summary_sha256']:
                raise ValueError('summary changed')
            targets.setdefault(ref['map_archive'],{})[name] = folder.parent
    for archive, selected in targets.items():
        with tarfile.open(catalog/archive) as tf:
            for name,folder in selected.items():
                ref = source[name]
                orig = tf.extractfile(name).read()
                replica = (folder / Path(name).name).read_bytes()
                if hashlib.sha256(orig).hexdigest()!=ref['map_sha256']:
                    raise ValueError('changed original ' + name)
                left, right = canonical(orig), canonical(replica)
                if left != right:
                    raise ValueError('unequal map data ' + name)
                rank = folder / (Path(name).stem + '.dev.jsonl')
                if digest(rank)!=ref['rank_sha256']:
                    raise ValueError('different ranking')
                labels=unique(rows(data/ref['domain']/'dev.jsonl'))
                check(labels, rank, dict(n=int(ref['n_dev']), ndcg10=float(ref['ndcg10']),
                                        recall50=float(ref['recall50'])))
                result[name] = dict(file_identical=orig==replica, storages=len(left[1]),
                                    raw_bytes=sum(map(len,left[1])), queries=len(labels))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('root', 'catalog', 'data'):
        parser.add_argument(field, type=Path)
    print(json.dumps(inspect(**vars(parser.parse_args())),indent=2,sort_keys=True))

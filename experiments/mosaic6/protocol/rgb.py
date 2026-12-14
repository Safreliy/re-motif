"""Standalone binary archive check, including train/test RGB collisions.

Before freeze run without --export-official. Labels in test files are skipped.
"""
from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path
import tarfile

import numpy as np

from . import load_tasks


def expect(test, tag):
    if not test:
        raise ValueError(tag)


def read_file(path, archive_sha, domain, export):
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024**2), b''):
            h.update(block)
    expect(h.hexdigest() == archive_sha, str(path))
    if domain == 'c100':
        train, query, offset = ['train.bin'], 'test.bin', 2
    else:
        train, query, offset = [f'data_batch_{i}.bin' for i in range(1, 6)], 'test_batch.bin', 1
    by_name = {}
    y = {}
    with tarfile.open(path, mode='r|gz') as source:
        for item in source:
            name = Path(item.name).name
            if name not in train+[query]:
                continue
            expect(name not in by_name, 'repeated file')
            n = 50_000 if name == 'train.bin' else 10_000
            data = source.extractfile(item).read()
            rows = np.frombuffer(data, np.uint8).reshape(n, 3072+offset)
            by_name[name] = [hashlib.sha256(row[offset:]).digest() for row in rows]
            if name in train:
                y[name] = rows[:, :offset].copy()
            elif export:
                (export/(domain+'.u8')).write_bytes(rows[:, offset-1].tobytes())
    return sum((by_name[k] for k in train), []), by_name[query], np.concatenate([y[k] for k in train])


def check_tasks(tasks, name, y, allowed):
    union = set()
    for task, t in tasks.items():
        if t['dataset'] != name:
            continue
        for which in ('fit', 'hold', 'confirm'):
            for c, row in zip(t['classes'], t.get(which, [])):
                if not row:
                    continue
                expect(not union.intersection(row) and len(row) == len(set(row)), 'ID overlap')
                expect((y[row, -1] == c).all(), 'fine classes')
                if name == 'c100':
                    expect((y[row, 0] == int(task[1:])).all(), 'coarse class')
                union.update(row)
        for r, support in t['support'].items():
            for fit, row in zip(t['fit'], support):
                order = sorted(fit, key=lambda i: hashlib.sha256(f'IV/{task}/{r}/{i}'.encode()).digest())
                expect(row == order[:500], 'support differs')
    expect(union == allowed, 'RGB cleanup differs')


def audit(split, archives, export=None):
    tasks = load_tasks(split)
    spec = json.loads(split.read_bytes())
    source = {d: read_file(p, spec['sha256'][d], d, export) for d, p in archives.items()}
    seen = {}
    result = {}
    for d, (_, rgb, _) in source.items():
        result[d] = dict(archive_sha=spec['sha256'][d], test_duplicates=[])
        for i, key in enumerate(rgb):
            if key in seen:
                result[d]['test_duplicates'].append([i, *seen[key]])
            else:
                seen[key] = [d, 'test', i]
        if export:
            result[d]['labels_sha'] = hashlib.sha256((export/(d+'.u8')).read_bytes()).hexdigest()
    for d, (rgb, _, y) in source.items():
        allowed, excluded = set(), []
        for i, key in enumerate(rgb):
            if key in seen:
                excluded.append([i, *seen[key]])
            else:
                seen[key] = [d, 'train', i]
                allowed.add(i)
        check_tasks(tasks, d, y, allowed)
        result[d].update(train_rows=len(allowed), excluded=excluded)
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('split', type=Path)
    parser.add_argument('c100', type=Path)
    parser.add_argument('c10', type=Path)
    parser.add_argument('--export-official', type=Path, help='after freeze only, existing folder')
    args = parser.parse_args()
    print(json.dumps(audit(args.split, {'c100': args.c100, 'c10': args.c10},
                           args.export_official), indent=2, sort_keys=True))


if __name__ == '__main__':
    main()

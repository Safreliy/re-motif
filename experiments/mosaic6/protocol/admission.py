"""Post-freeze only. Verify deployed schedule and official query ID lists."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from . import load_tasks, orders
from .raw import check, compact, query, file_sha

LOCK = '5842128e69c6e8223837f317f564c5529ea4667e5dd200a989b8dd539d1cd672'
SHIPMENT = '69d14a203b617024ddb4ddb64df7e94002564b6f5d3f68682848c037661d2208'


def audit(lock_path, schedule_path, *, check_packet=False, label_dir=None):
    check(file_sha(lock_path) == LOCK, 'different official lock')
    lock = json.loads(lock_path.read_bytes())
    if check_packet:
        check(file_sha(schedule_path) == SHIPMENT, 'different packed schedule')
    with ZipFile(schedule_path) as archive:
        names = sorted(archive.namelist())
        check(names == sorted(lock['plans']), 'plan inventory')
        for name in names:
            check(sha256(archive.read(name)).hexdigest() == lock['plans'][name], 'plan digest')
    tasks = load_tasks('docs/mosaic5/splits.json')
    path = Path('docs/mosaic5/test.json')
    check(file_sha(path) == lock['test_sha'], 'unexpected test list')
    indices = json.loads(path.read_bytes())
    check(set(indices) == set(orders()[0]+['c10all']), 'unexpected test tasks')
    labels = {}
    if label_dir:
        labels = {k: np.fromfile(label_dir/(k+'.u8'), np.uint8) for k in ('c100', 'c10')}
        for domain, size in [('c100', 100), ('c10', 10)]:
            y = labels[domain]
            check(len(y) == 10000 and np.array_equal(np.bincount(y), np.full(size, 10000//size)),
                  'official label counts')
    seen = dict(c100=set(), c10=set())
    inventory = {}
    for t, data in indices.items():
        domain = tasks[t]['dataset']
        check(len(data) == len(tasks[t]['classes']), 'number of classes')
        for row in data:
            check(len(row) == (100 if domain == 'c100' else 1000) and
                  0 <= row[0] and row[-1] < 10000 and sorted(set(row)) == row,
                  'invalid, duplicate or unsorted ID')
            check(not seen[domain].intersection(row), 'reused ID')
            seen[domain].update(row)
        if labels:
            expected, _ = query(tasks, t, 'test', labels)
            check(np.array_equal(np.concatenate(data), expected), 'wrong official labels')
        inventory[t] = dict(size=sum(map(len, data)), classes=tasks[t]['classes'],
                            sha256=sha256(compact(data).encode()).hexdigest())
    return dict(lock=LOCK, plans=len(names), test_sha=lock['test_sha'], tasks=inventory,
                official_rows={k: len(v) for k, v in seen.items()},
                label_hashes={k: sha256(v.tobytes()).hexdigest() for k, v in labels.items()})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('lock', type=Path)
    p.add_argument('schedule', type=Path)
    p.add_argument('--check-packet', action='store_true', help='only on the ZIP retrieved from the GPU workspace')
    p.add_argument('--labels', type=Path)
    args = p.parse_args()
    print(json.dumps(audit(args.lock, args.schedule, check_packet=args.check_packet,
                           label_dir=args.labels), sort_keys=True, indent=2))


if __name__ == '__main__':
    main()

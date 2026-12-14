"""Verify exported NM3 byte streams against the hashes recorded on the RTX.

From the combined repository root, run
    python -B experiments/mosaic3/verify_payload.py --data /tmp/mosaic3_data_7f7a2ea

Requires NumPy and the verified image cache. Loads original class IDs from train,
checks the saved predictions, and rebuilds packets without training or GPU access.
"""
import argparse
import base64
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path

import data
import export

CODE = Path(__file__).resolve().parent
ROOT = CODE.parents[1] / 'docs' / 'mosaic3' / 'operator'


def records(path):
    with gzip.open(path) as stream:
        yield from map(json.loads, stream)


def check_sha(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f'SHA-256 mismatch in {path}')


def verify(cache):
    if not __debug__:
        raise RuntimeError('Run without -O to enable assertions')
    data.verify(cache)
    payloads = json.loads((ROOT / 'packed.json').read_bytes())['groups']
    assert len(payloads) == 400
    totals = Counter()
    by_queue = {}
    for path in sorted(ROOT.glob('*01.plan.json')):
        plan = json.loads(path.read_bytes())
        for name, sha in plan['code'].items():
            check_sha(CODE / name, sha)
        for queue, sha in plan['queues'].items():
            assert queue not in by_queue, queue
            by_queue[queue] = 0
            folder = ROOT / queue
            check_sha(folder / (queue + '.json'), sha)
            groups = defaultdict(dict)
            for row in records(folder / 'logs.jsonl.gz'):
                assert all(plan['code'][k] == v for k, v in row['code'].items()), row['id']
                totals['records'] += 1
                if row['phase'] == 'test':
                    assert row['freeze'] == plan['freeze'], row['id']
                    pred = base64.b64decode(row['pred_b64'], validate=True)
                    assert len(pred) == row['n'], row['id']
                    assert hashlib.sha256(pred).hexdigest() == row['pred_hash'], row['id']
                    totals['test_predictions'] += len(pred)
                group = groups[row['config']['id']]
                assert row['task'] not in group, row['id']
                group[row['task']] = row
            archive = folder / 'models.jsonl.gz'
            deploy = {}
            if archive.exists():
                for model in records(archive):
                    assert model['id'] not in deploy, model['id']
                    deploy[model['id']] = model
            for key, group in sorted(groups.items()):
                if not any(row['model'] for row in group.values()):
                    continue
                batch = []
                for task, row in sorted(group.items()):
                    assert row['model'], row['id']
                    labels = list(data.classes(cache, row['dataset'], max(task, 0)))
                    batch.append(dict(deploy.pop(row['id']), class_ids=labels))
                blob = export.pack(batch)
                assert export.pack(export.unpack(blob)) == blob, key
                totals['packets'] += 1
                by_queue[queue] += len(batch)
                if queue == 'main' and key in payloads:
                    assert sorted(group) == [16, 17, 18, 19], key
                    assert hashlib.sha256(blob).hexdigest() == payloads.pop(key)['payload_sha256'], key
                    totals['gpu_hashes'] += 1
                    totals['checked_bytes'] += len(blob)
            assert not deploy, queue
    assert not payloads, 'Unmatched RTX packet hashes'
    totals.update(queues=len(by_queue), maps=sum(by_queue.values()))
    assert totals == dict(queues=18, records=47742, maps=2404, packets=659,
                          gpu_hashes=400, checked_bytes=3230400, test_predictions=29480000)
    return dict(totals=totals, maps_by_queue=by_queue)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True, help='Verified Mosaic III dataset cache')
    print(json.dumps(verify(parser.parse_args().data), indent=2))

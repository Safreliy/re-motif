"""Cross-check streamed current-task class decisions without torch or logits."""
import argparse
import base64
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from .panel import read_rows
from .raw import check


def verify(rows, streams, *, phase):
    indexed = {r['name']: r for r in rows}
    check(len(indexed) == len(rows) and rows, 'duplicate or missing score rows')
    checked = set()
    count = 0
    answers = 0
    for name, encoded in streams:
        check(name in indexed and name not in checked, 'unknown or repeated class row '+name)
        r = indexed[name]
        checked.add(name)
        check(r['phase'] == phase, 'wrong phase')
        task = r['task']
        n = 10 if task == 'c10all' else 5
        per = 1000 if n == 10 else 150 if phase == 'hold' else 100
        b = base64.b64decode(encoded, validate=True)
        check(hashlib.sha256(b).hexdigest() == r['predictions'][task], 'class digest '+name)
        pred = np.frombuffer(b, np.uint8).reshape(len(r['steps']), n, per)
        check((pred < n).all(), 'invalid class')
        hits = (pred == np.arange(n)[None, :, None]).sum(axis=(1, 2))
        check(np.array_equal(100*hits/(n*per), r['accuracy']), 'accuracy '+name)
        check(r['matrix'][task] == r['accuracy'][-1], 'diagonal '+name)
        count += pred.size
        answers += int(hits.sum())
    check(checked == indexed.keys(), 'missing class record')
    return dict(models=len(checked), checkpoint_predictions=count, correct=answers)


def decode(files):
    for path in files:
        with gzip.open(path) as fh:
            for line in fh:
                yield json.loads(line)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scores', type=Path, nargs='+', required=True)
    parser.add_argument('--classes', type=Path, nargs='+', required=True)
    parser.add_argument('--phase', choices=['hold', 'confirm', 'test'], required=True)
    args = parser.parse_args()
    rows = list(read_rows(args.scores))
    print(json.dumps(verify(rows, decode(args.classes), phase=args.phase), indent=2))


if __name__ == '__main__':
    main()

"""Rebuild scores from row IDs, labels and logits. No torch or trainer imports."""
import argparse
import base64
import gzip
from contextlib import contextmanager, nullcontext
import hashlib
import json
from pathlib import Path

import numpy as np

from . import ids, load_tasks, orders


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def file_sha(path):
    return sha(path.read_bytes())


def compact(obj):
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False)


def check(value, message):
    if not value:
        raise ValueError(message)


def query(tasks, task, phase, labels):
    t = tasks[task]
    if phase == 'test':
        check(t['split'] == 'target', 'test requested on development')
        y = labels[t['dataset']]
        check(y.shape == (10000,), 'expected 10,000 official labels')
        rows = [np.flatnonzero(y == c) for c in t['classes']]
        size = 1000 if task == 'c10all' else 100
    else:
        check(phase in ('hold', 'confirm') and t['split'] == 'validation',
              'invalid development query')
        rows = t[phase]
        size = 150 if phase == 'hold' else 100
    check(all(len(row) == size for row in rows), 'unexpected query size')
    return np.concatenate(rows), np.repeat(np.arange(len(rows)), size)


def same_ids(npz, field, expected):
    arr = npz[field]
    check(arr.dtype.kind in 'iu' and np.array_equal(arr, expected), 'wrong '+field)


def score(npz, task, tasks, phase, labels, nsteps=None, classes=None):
    suffix = '' if nsteps is not None else '_'+task
    idx, expected = query(tasks, task, phase, labels)
    same_ids(npz, 'ids'+suffix, idx)
    same_ids(npz, 'labels'+suffix, expected)
    logits = npz['logits'+suffix]
    shape = (len(idx), len(tasks[task]['classes']))
    if nsteps is not None:
        shape = (nsteps,)+shape
    check(logits.dtype == np.float32 and logits.shape == shape and
          np.isfinite(logits).all(), 'invalid logits'+suffix)
    pred = logits.argmax(axis=-1)
    if classes is not None:
        classes.append(base64.b64encode(pred.astype('uint8').tobytes()).decode('ascii'))
    hits = (pred == expected).sum(axis=-1)
    return (100*hits/len(idx)).tolist(), sha(pred.astype('uint8').tobytes())


def history(r):
    dev = r['phase'] != 'test'
    task, mode, order, pos = (r[k] for k in ('task', 'mode', 'order', 'pos'))
    if mode == 'reset':
        check(order == -1 and pos == 1, 'bad reset index')
        return [task]
    check(mode == 'cum' and 0 <= order < len(orders(dev)), 'bad order')
    seq = orders(dev)[order]
    if task == 'c10all':
        check(pos == 9 and not dev, 'bad external index')
        return [task]
    check(1 <= pos <= len(seq) and task == seq[pos-1], 'wrong task position')
    return seq[:pos]


def proposal_digest(r):
    """Fingerprint distinct interventions, ignoring donor names and metadata."""
    keys = []
    for proposal in r['proposals']:
        pos = sorted(proposal['positions'])
        check(pos and len(set(pos)) == len(pos) and pos[0] >= 0, 'bad positions')
        new = proposal.get('definition')
        if new is None:
            check(proposal['target'] != proposal['parent'], 'empty edit')
            target = ['target', proposal['target']]
        else:
            target = [new['kind'], new['left'], new['right']]
        keys.append(compact([pos, target]))
    check(len(set(keys)) == len(keys), 'duplicate intervention')
    check(-1 <= r['choice'] < len(keys), 'incorrect winner')
    return sha(compact(keys).encode())


def independent(path, root, tasks, phase, labels=None, require_pt=False, classes=None):
    raw = path.read_bytes()
    r = json.loads(raw)
    check(r['phase'] == phase, 'wrong phase')
    check(root.joinpath(r['name']+'.json').resolve() == path.resolve(), 'wrong name')
    seq = history(r)
    task = r['task']
    support = ids(tasks, task, r['k'], r['seed'])
    check(sha(compact(support).encode()) == r['support_sha'], 'wrong support digest')
    steps = r['steps']
    times = np.asarray(r['times'])
    check(len(steps) > 1 and steps[0] == 0 and steps == sorted(set(steps)),
          'unsorted or missing steps')
    check(times.shape == (len(steps),) and np.isfinite(times).all() and
          (times >= 0).all() and (np.diff(times) >= 0).all(), 'invalid timing')
    npz_path = path.with_suffix('.npz')
    check(file_sha(npz_path) == r['npz_sha'], 'NPZ digest')
    if require_pt:
        check(file_sha(path.with_suffix('.pt')) == r['pt_sha'], 'model digest')
        check(path.with_suffix('.pt').stat().st_size == r['bytes'] <= 2**21, 'model storage')
        if r['parent']:
            parent = root / (r['parent']+'.pt')
            check(file_sha(parent) == r['parent_sha'], 'parent digest')
    with np.load(npz_path, allow_pickle=False) as z:
        same_ids(z, 'support_id', np.concatenate(support))
        curve, digest = score(z, task, tasks, phase, labels, len(steps), classes)
        matrix, hashes = {task: curve[-1]}, {task: digest}
        for t in seq[:-1]:
            matrix[t], hashes[t] = score(z, t, tasks, phase, labels)
    # Deliberately never read r['accuracy'] or r['matrix'] here.
    result = {k: r[k] for k in (
        'name', 'phase', 'method', 'inner', 'mode', 'seed', 'order', 'pos', 'task',
        'k', 'parent', 'parent_sha', 'pt_sha', 'npz_sha', 'support_sha', 'steps',
        'times', 'bytes', 'seconds', 'probe', 'batch')}
    for key in ('head_sha', 'batch_sha', 'aug_sha', 'choice', 'recipe', 'batch120_sha',
                'aug120_sha', 'peak', 'rule', 'placement', 'seal', 'update', 'graph',
                'rollback', 'freeze_bn', 'strength', 'lr', 'z', 'bootstrap_bn',
                'counter_order', 'counter_pos'):
        if key in r:
            result[key] = r[key]
    if 'proposals' in r:
        result['n_candidates'] = len(r['proposals'])
        result['proposals_sha'] = proposal_digest(r)
        if 'count' in r:
            check(r['count'] == result['n_candidates'], 'candidate budget mismatch')
        if 'ce' in r:
            values = np.asarray(r['ce'])
            check(values.shape == (len(r['proposals'])+1,) and np.isfinite(values).all(),
                  'invalid candidate objective')
            check(int(np.argmin(values))-1 == r['choice'], 'winner differs')
        if r['choice'] >= 0:
            p = r['proposals'][r['choice']]
            result['edit_kind'] = 'birth' if p.get('definition') is not None else 'route'
            result['edit_sites'] = len(p['positions'])
    result.update(json_sha=sha(raw), accuracy=curve, matrix=matrix, predictions=hashes)
    return result


def compare(root, result):
    raw = (root/(result['name']+'.json')).read_bytes()
    check(sha(raw) == result['json_sha'], 'changed input')
    r = json.loads(raw)
    check(len(r['accuracy']) == len(result['accuracy']) and
          np.allclose(result['accuracy'], r['accuracy'], atol=1e-5, rtol=0),
          'stored curve differs')
    check(set(r['matrix']) == set(result['matrix']) and all(
        abs(r['matrix'][key]-v) <= 1e-5 for key, v in result['matrix'].items()),
        'stored matrix differs')


@contextmanager
def compressed(path):
    with path.open('wb') as raw:
        with gzip.GzipFile(filename='', mode='wb', fileobj=raw, mtime=0) as fh:
            yield fh


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('plans', nargs='+')
    parser.add_argument('--split', default='docs/mosaic5/splits.json')
    parser.add_argument('--phase', choices=['hold', 'confirm', 'test'], required=True)
    parser.add_argument('--c100', type=Path, help='raw uint8 fine labels in official order')
    parser.add_argument('--c10', type=Path)
    parser.add_argument('--classes', type=Path, help='additional gzipped JSONL class predictions')
    parser.add_argument('--pt', action='store_true')
    parser.add_argument('--compare', action='store_true', help='second pass on saved scores')
    args = parser.parse_args()
    if args.compare:
        rows = args.output.read_text().splitlines()
        check(rows, 'empty scan')
        for line in rows:
            row = json.loads(line)
            check(row['phase'] == args.phase, 'wrong phase')
            compare(args.root, row)
        print('matched', len(rows))
        return
    tasks = load_tasks(args.split)
    labels = {}
    if args.phase == 'test':
        for name, path in [('c100', args.c100), ('c10', args.c10)]:
            if path is not None:
                labels[name] = np.fromfile(path, dtype=np.uint8)
    tmp = args.output.with_suffix('.partial')
    count = 0
    tmp_classes = args.classes.with_suffix('.partial') if args.classes else None
    stream = compressed(tmp_classes) if tmp_classes else nullcontext()
    with tmp.open('w', encoding='utf8', newline='\n') as fh, stream as pred:
        for plan in args.plans:
            paths = sorted((args.root/plan).glob('*.npz'))
            check(paths, 'no NPZ files in '+plan)
            for path in paths:
                try:
                    classes = [] if pred else None
                    row = independent(path.with_suffix('.json'), args.root, tasks,
                                      args.phase, labels, args.pt, classes)
                except Exception as error:
                    raise RuntimeError(str(path)) from error
                fh.write(compact(row)+'\n')
                if pred:
                    pred.write((compact([row['name'], classes[0]])+'\n').encode('ascii'))
                count += 1
    if tmp_classes:
        tmp_classes.replace(args.classes)
    tmp.replace(args.output)
    print(count, file_sha(args.output))


if __name__ == '__main__':
    main()

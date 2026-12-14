"""Index API. All train IDs refer to binary CIFAR rows, sorted by local class."""
from hashlib import sha256
import json
from pathlib import Path

SHA = '3d167866fd444ed7a5b9c9192da9a1fcef77504f06abc2961cf36ac525ab3b57'


def load_tasks(path):
    raw = Path(path).read_bytes().replace(b'\r\n', b'\n')
    if sha256(raw).hexdigest() != SHA:
        raise ValueError('wrong splits.json')
    return json.loads(raw)['tasks']


def orders(dev=False):
    if dev:
        return [['c10', 'c11'], ['c11', 'c10']]
    p = list(range(12, 20))
    q = [15, 18, 12, 17, 14, 19, 13, 16]
    return [[f'c{i:02d}' for i in seq] for seq in (p, p[::-1], q, q[::-1])]


def adapt_seed(task, seed):
    return 101000 * seed + (20 if task == 'c10all' else int(task[1:]))


def ids(tasks, task, k, seed, phase='support'):
    """For dev/target only. Source tasks use their full V fit/hold lists."""
    t = tasks[task]
    if t['split'] == 'source' or k not in (20, 100) or not 0 <= seed < 32:
        raise ValueError((task, k, seed))
    if phase in ('hold', 'confirm') and t['split'] == 'validation':
        return [list(row) for row in t[phase]]
    lo, hi = {'support': (0, k), 'fit': (0, 4*k//5), 'select': (4*k//5, k)}[phase]
    if seed < 3:
        return [row[lo:hi] for row in t['support'][str(seed)]]
    def key(i):
        return sha256(f'IV/{task}/{seed}/{i}'.encode()).digest()
    return [sorted(row, key=key)[lo:hi] for row in t['fit']]

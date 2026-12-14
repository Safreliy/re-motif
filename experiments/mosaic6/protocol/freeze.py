"""Verify a deployment tree before evaluation, independently of release.py.

Only scripts, plans and the train split are opened. No training or inference.
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
from zipfile import ZipFile

from . import ids, load_tasks, orders
from .raw import check, compact, sha


def digest_config(job):
    ignored = {'seed', 'name', 'parent', 'order', 'pos', 'mode', 'history', 'task',
               'inner', 'k'}
    config = {k: v for k, v in job.items() if k not in ignored}
    return sha(compact(config).encode())


def check_order(job, previous):
    """Validate the exact history from IDs, even for an external-transfer job."""
    mode, order = job['mode'], job['order']
    task = job['task']
    sequences = orders(job['phase'] != 'test')
    if mode == 'reset':
        check(order == -1 and job['history'] == [] and job['pos'] == 1, 'bad reset')
    else:
        check(mode == 'cum' and 0 <= order < len(sequences), 'bad sequence')
        seq = sequences[order]
        seq = seq+['c10all'] if job['phase'] == 'test' else seq
        index = seq.index(task)
        check(job['pos'] == index+1 and job['history'] == seq[:index], 'wrong history')
        if index:
            check(job['parent'] == previous.get((job['inner'], order, seq[index-1])),
                  'not the preceding snapshot')
    key = job['inner'], order, task
    check(key not in previous, 'duplicated task within branch')
    previous[key] = job['name']


def check_panel(jobs, expected_orders, *, reset=True, phase='test'):
    """Verify one paired seed × K plan. Return the unique starting references."""
    check(jobs and len({j['seed'] for j in jobs}) == 1, 'empty or mixed seeds')
    check(len({j['k'] for j in jobs}) == 1, 'multiple budgets')
    check(len({digest_config(j) for j in jobs}) == 1, 'unpaired configuration')
    check(len({j['name'] for j in jobs}) == len(jobs), 'duplicate name')
    archive, starts = {}, {}
    for j in jobs:
        check(j['phase'] == phase and j['method'] == 'growth', 'phase or method')
        check(0 < j['probe'] <= 80 and 0 < j['count'] <= 16 and
              0 < j['steps'][-1] <= 300 and j['steps'] == sorted(set(j['steps']))
              and j['steps'][0] == 0, 'out of registered budget')
        check_order(j, archive)
        if not j['history']:
            source = starts.setdefault(j['inner'], j['parent'])
            check(j['parent'] == source, 'start differs')
    check(len(starts) == 2 and 'identity' in starts, 'not main 2x2')
    order_ids = ([-1] if reset else [])+list(expected_orders)
    tasks = orders(phase != 'test')[0]+(['c10all'] if phase == 'test' else [])
    expected = {(a, o, t) for a in starts for o in order_ids for t in tasks}
    check(expected == set(archive), 'incomplete factorial design')
    return starts


class Delivery:
    """Read compact flat plan bundles, resolving sources from a merged checkout."""
    def __init__(self, path, sources):
        self.path = path
        self.arc = ZipFile(path) if path.is_file() else None
        self.sources = list(sources)+[Path('experiments/mosaic6'), Path('experiments/mosaic6/runner'),
                                      Path('experiments/mosaic6/model'), Path('experiments/mosaic6/diagnostics'),
                                      Path('experiments/mosaic5'), Path('docs/mosaic5')]
        if self.arc:
            files = self.arc.namelist()
            check(len(files) == len(set(files)), 'duplicate archive entry')

    def read(self, key):
        check(not Path(key).is_absolute() and '..' not in Path(key).parts, 'relative path')
        if self.arc and 'runner/'+key in self.arc.namelist():
            return self.arc.read('runner/'+key)
        if self.arc and key in self.arc.namelist():
            return self.arc.read(key)
        if not self.arc and (self.path/key).is_file():
            return (self.path/key).read_bytes()
        check(not key.endswith('.plan'), 'missing plan '+key)
        for folder in self.sources:
            if (folder/key).is_file():
                return (folder/key).read_bytes()
        raise FileNotFoundError(key)


def verify_hashes(root, lock):
    for mapping in ('sources', 'plans'):
        for path, expected in lock[mapping].items():
            check(not Path(path).is_absolute() and '..' not in Path(path).parts, 'relative path')
            check(sha(root.read(path)) == expected, 'SHA mismatch '+path)
    staged = [x.removesuffix('.plan') for batch in lock['stages'] for x in batch]
    expected = [x.removesuffix('.plan') for x in lock['plans']]
    check(len(staged) == len(set(staged)), 'duplicate stage')
    prior = [f'ms{s:02}' for s in range(20)]
    check(set(expected)-set(staged) == set(prior) and not set(staged)-set(expected),
          'wrong pretraining list or extra stage')
    return prior+staged


def controls(jobs, tag, main):
    kind, k, seed = tag.groups()
    seen = defaultdict(dict)
    expected = {('fixed', x): 36 for x in ('silu', 'deep', 'untied')} if kind == 'u' else {
        ('frozen', 'identity'): 9, ('frozen', 'silu'): 9,
        ('nogrowth', 'identity'): 36, ('nogrowth', 'silu'): 36,
        ('plain', 'plain'): 36, ('cnn', 'cnn'): 9}
    for j in jobs:
        method, inner = j['method'], j['inner']
        check((method, inner) in expected, 'unknown control')
        check(j['seed'] == int(seed) and j['k'] == int(k), 'control origin')
        check_order(j, seen[method, inner])
        if not j['history']:
            src = 'ms' if inner in ('identity', 'silu') else 'es'
            expected_parent = f'{src}{seed}/{inner}{int(seed)}' if method != 'cnn' else ''
            check(j['parent'] == expected_parent, 'different starting bank')
        if method in ('cnn', 'frozen'):
            check(j['mode'] == 'reset', 'unexpected control inheritance')
        check(j['batch'] == main['batch'], 'control batch')
        if method == 'cnn':
            check(j['probe'] == 0 and j['steps'][-1] == 400 and 120 in j['steps'], 'CNN budget')
        else:
            check(j['steps'] == main['steps'] and j['probe'] == main['probe'], 'control steps')
            check(j['count'] == (main['count'] if method == 'nogrowth' else 0), 'control edits')
    check({k: len(v) for k, v in seen.items()} == expected, 'control grid')


def source_jobs(jobs, tag):
    group, s = tag.groups()
    expected = {'identity','silu'} if group == 'm' else {'plain','deep','untied'}
    check({j['config']['inner'] for j in jobs} == expected and len(jobs) == len(expected),
          'source variants')
    for j in jobs:
        check(j['seed'] == int(s) and j['steps'] == 2000 and j['batch'] == 256 and
              j['config']['width'] == 64, 'source configuration')


def audit(path, sources=()):
    root = Delivery(path, sources)
    lock = json.loads(root.read('lock.json'))
    stages = verify_hashes(root, lock)
    tasks = load_tasks('docs/mosaic5/splits.json')
    check(lock['sources']['splits.json'] == sha(Path('docs/mosaic5/splits.json').read_bytes()),
          'wrong split')
    check(lock['first_extension'] == 7, 'extension boundary')
    check(lock['primary'] == 'a13.1' and not lock['secondary'], 'wrong primary recipe')
    check(lock['source_prereqs'] == [f'ms{i:02}.plan' for i in range(20)], 'prerequisites')
    check(len(lock['guards']) == len(lock['stages']), 'missing guard')
    check(lock['test_sha'] == sha(Path('docs/mosaic5/test.json').read_bytes()), 'query ID digest')
    check(lock['stages'][0] == [f'm20s{i:02}.plan' for i in range(20)], 'primary volume')
    check(lock['stages'][1] == [f'm100s{i:02}.plan' for i in range(5)], 'robustness volume')
    main = None
    generated = set()
    probe_rows = 0
    inventory = {}
    supports = set()
    totals = Counter()
    blocks = defaultdict(list)
    sources = {}
    unique = defaultdict(set)
    for stage in stages:
        plan = json.loads(root.read(stage+'.plan'))
        jobs = plan.get('jobs', [])
        tag = re.fullmatch(r'([mgx])(20|100)s(\d+)', stage)
        if tag:
            family, k, s = tag.groups()
            k, s = int(k), int(s)
            starts = check_panel(jobs, [3] if family == 'x' else [0, 1, 2], reset=family != 'x')
            check(jobs[0]['seed'] == s and jobs[0]['k'] == k, 'wrong seed/K in plan name')
            check(plan['entry'] == 'trainer.py', 'unexpected main entry')
            unique[family].add(digest_config(jobs[0]))
            blocks[family+str(k)].append(s)
            for inner, name in starts.items():
                check(name in inventory, 'source unavailable at start')
                check(inventory[name]['seed'] == s and inventory[name]['config']['inner'] == inner,
                      'source seed or branch')
                key = ('m' if family == 'x' else family, inner, s)
                check(sources.setdefault(key, name) == name, 'inconsistent start across k or orders')
            if main is None:
                main = jobs[0]
                check(main['lr'] == .00015 and main['strength'] == .02 and
                      main['freeze_bn'] and main['placement'] == 'late2' and
                      main['rule'] == 'robust' and main['z'] == 1 and main['count'] == 8
                      and main['probe'] == 40 and main['batch'] == 64
                      and main['steps'] == [0, 30, 60, 90, 120], 'fixed recipe differs')
            if family == 'x':
                links = lock['reset_links'][stage]
                check(len(links) == 18, 'missing extension controls')
                for job in jobs:
                    ref = inventory[links[job['inner']+'/'+job['task']]]
                    check(ref['seed'] == s and ref['task'] == job['task'] and
                          ref['inner'] == job['inner'] and ref['k'] == k and
                          ref['mode'] == 'reset', 'wrong extension reset')
            for j in jobs:
                if (j['task'], k, s) in supports:
                    continue
                supports.add((j['task'], k, s))
                support = ids(tasks, j['task'], k, s)
                check(all(len(t) == k for t in support), 'short support')
        elif source := re.fullmatch(r'([me])s(\d{2})', stage):
            check(plan['entry'] == 'source.py', 'wrong pretrain executable')
            source_jobs(jobs, source)
        elif control := re.fullmatch(r'([cu])(20|100)s(\d{2})', stage):
            check(plan['entry'] == 'trainer.py', 'wrong control executable')
            controls(jobs, control, main)
        elif probe := re.fullmatch(r't20s(\d{2})', stage):
            s = int(probe[1])
            expected = dict(entry='official_probe.py', seeds=[s], orders=[0, 1, 2],
                            plans=[f'm20s{s:02}'], expected=42)
            check(plan == expected and s < 20, 'replay subset')
            probe_rows += plan['expected']
            totals[plan['entry']] += plan['expected']
        elif stage in ('trace', 'p07', 'p08'):
            if stage == 'trace':
                check(plan['entry'] == 'diagnose.py' and len(jobs) == 19, 'trace count')
                for j in jobs:
                    ref = inventory[j['path'].removesuffix('.pt')]
                    check(ref['task'] == j['task'] and ref['k'] == 20 and ref['seed'] == 0,
                          'trace source')
            else:
                check(plan['entry'] == 'latency.py' and plan['task'] == 'c12', 'latency')
                for j in jobs:
                    ref = inventory[j['name']]
                    check(ref['task'] == plan['task'] and ref['inner'] == j['inner'] and
                          ref['seed'] == plan['seed'] and ref['k'] == plan['k'], 'latency source')
            totals[plan['entry']] += len(jobs)
            continue
        elif longer := re.fullmatch(r'ws(\d{2})', stage):
            check(plan['entry'] == 'more_source.py' and len(jobs) == 2, 'counterfactual bank')
            for j in jobs:
                check(j['lr'] == main['lr'] and j['strength'] == main['strength'] and
                      j['parent'] == 'ms'+longer[1]+'/'+j['inner']+str(j['seed']), 'step control')
                generated.update(j['name']+'_'+str(i) for i in range(1,9))
        elif counter := re.fullmatch(r'w20s(\d{2})', stage):
            check(plan['entry'] == 'trainer.py' and len(jobs) == 48, 'counter volume')
            keys = set()
            for j in jobs:
                o, pos, inner = j['counter_order'], j['counter_pos'], j['inner']
                check(0 <= o < 3 and 2 <= pos <= 9 and inner in ('identity', 'silu'), 'counter index')
                check(j['task'] == (orders()[o]+['c10all'])[pos-1] and j['mode'] == 'reset'
                      and j['order'] == -1 and j['pos'] == 1 and not j['history'], 'counter history')
                check(j['parent'] == f"ws{counter[1]}/{inner}{j['seed']}_{pos-1}", 'counter source')
                check(j['method'] == 'longer' and j['k'] == 20 and j['seed'] == int(counter[1]),
                      'counter budget')
                cfg = {k: v for k, v in j.items() if k not in ('counter_order','counter_pos')}
                check(digest_config(dict(cfg, method='growth')) == digest_config(main),
                      'counter adaptation differs')
                keys.add((o,pos,inner))
            check(len(keys) == 48, 'duplicate counterfactual')
        else:
            raise ValueError('unknown stage '+stage)
        for j in jobs:
            check(j['name'] not in inventory, 'duplicate job name')
            check(j['name'].startswith(stage+'/'), 'wrong job path')
            if j.get('parent'):
                check(j['parent'] in inventory or j['parent'] in generated, 'forward reference '+j['parent'])
            check(j.get('phase', 'test') == 'test', 'development job inside frozen schedule')
            inventory[j['name']] = j
        totals[plan['entry']] += len(jobs)
    for family, configs in unique.items():
        check(len(configs) == 1, 'different recipes across seeds')
    if 'x' in unique:
        check(unique['x'] == unique['m'], 'different recipe for extension')
    check('m20' in blocks and 'm100' in blocks, 'missing main block')
    for name, seeds in blocks.items():
        check(sorted(seeds) == list(range(len(seeds))) and len(seeds) <= 32,
              'noncontiguous seeds '+name)
    check(probe_rows == 840 and len(generated) == 48, 'diagnostics or control coverage')
    return dict(probe_rows=probe_rows, extra_snapshots=len(generated), lock_sha=sha(root.read('lock.json')), sources=len(lock['sources']),
                plans=len(stages), jobs=len(inventory), counts=dict(totals),
                panels={k: sorted(v) for k, v in blocks.items()},
                configs={k: sorted(v) for k, v in unique.items()})


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--sources', type=Path, nargs='*', default=[])
    args = parser.parse_args()
    print(json.dumps(audit(args.root, args.sources), indent=2, sort_keys=True))


if __name__ == '__main__':
    main()

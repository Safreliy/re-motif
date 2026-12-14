"""Run next to official artifacts. Emit only summaries, integrity counts and hashes."""
import argparse
from collections import Counter
from functools import lru_cache
import gzip
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from . import ids, load_tasks, orders
from . import classes, controls, counter, coverage, decompose, official, sensitivity
from .panel import read_rows
from .raw import check, compact, file_sha, sha


def build_zipapp(path):
    """Reproducible self-contained Python verifier, NumPy required."""
    from zipfile import ZipInfo
    with ZipFile(path, 'w') as dest:
        dest.writestr(ZipInfo('__main__.py'), 'from protocol.pipeline import main\nmain()\n')
        for p in sorted(Path(__file__).parent.glob('*.py')):
            if p.name == 'test_protocol.py':
                continue
            dest.writestr(ZipInfo('protocol/'+p.name), p.read_bytes(), compress_type=ZIP_DEFLATED)
    print(file_sha(Path(path)))


def validate(plans, root, tags, tasks):
    @lru_cache(None)
    def support(t, k, s):
        return sha(compact(ids(tasks, t, k, s)).encode())

    totals, checkpoints = Counter(), Counter()
    rows, digests = [], {}
    for tag in tags:
        scorefile = root/(tag+'scores.jsonl.gz')
        predfile = root/(tag+'classes.jsonl.gz')
        scores = list(read_rows([scorefile]))
        totals.update(coverage.verify(plans[tag], scores, support))
        checkpoints.update(classes.verify(scores, classes.decode([predfile]), phase='test'))
        rows.extend(scores)
        for path in (predfile, scorefile):
            digests[path.name] = file_sha(path)
    check(totals['current_logits'] == checkpoints['checkpoint_predictions'], 'count mismatch')
    return rows, dict(plans=len(tags), scores=dict(totals), classes=dict(checkpoints),
                      mismatches=0, inputs_sha256=digests)


def batch(args):
    stage = args.stage
    tasks = load_tasks(args.split)
    plans = coverage.expected(args.lock, args.schedule)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    def block(prefix, n):
        return [f'{prefix}s{i:02}' for i in range(n)]
    tags = []
    if stage == 'primary':
        tags = block('m20',20)+block('m100',5)
    elif stage == 'k20':
        tags = block('m20',20)
    elif stage == 'controls':
        tags = [t for n in ('m20','m100','c20','c100') for t in block(n,3)]
    elif stage == 'depth':
        tags = block('u20',3)+block('u100',3)
    elif stage == 'counter':
        tags = block('m20',3)+block('w20',3)
    elif stage == 'probe':
        tags = block('m20',20)
    elif stage == 'check':
        tags = args.plans or [t for t in plans if (args.root/(t+'scores.jsonl.gz')).exists()]
    check(tags and len(tags)==len(set(tags)), 'invalid plan list')
    rows, audit = validate(plans, args.root, tags, tasks)
    def write(name, data):
        path = out/(name+'.json')
        raw = (json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2)+'\n').encode()
        tmp = path.with_suffix('.partial')
        tmp.write_bytes(raw)
        tmp.replace(path)
        print(name, len(raw), sha(raw), flush=True)
    if stage in ('k20', 'primary'):
        full = stage == 'primary'
        report = official.report(rows, tasks, 20, 5 if full else 0, 3)
        write('summary' if full else 'k20', report)
        if full:
            write('sensitivity', {k: sensitivity.sensitivity(table)
                                  for k, table in report['c100'].items()})
    elif stage in ('controls', 'depth'):
        result = {'c100': {}, 'c10all': {}}
        seqs, seeds = orders()[:3], [0, 1, 2]
        depth = stage == 'depth'
        for k in (20, 100):
            index = controls.verify([r for r in rows if r['k'] == k], seqs, seeds, depth=depth)
            for key in result:
                result[key][str(k)] = controls.build(index, seeds, seqs, external=key=='c10all',
                                                     depth=depth)
        write(stage, result)
    elif stage == 'counter':
        write(stage, {key: counter.comparisons(rows, [0, 1, 2], [0, 1, 2], external=key=='c10all')
                      for key in ('c100', 'c10all')})
    elif stage == 'probe':
        evidence = []
        for tag in block('t20', 20):
            path = args.root/(tag+'.json.gz')
            audit['inputs_sha256'][path.name] = file_sha(path)
            with gzip.open(path) as f:
                evidence.extend(json.load(f))
        write('decomposition', decompose.decompose(rows, evidence, list(range(20)), [0,1,2]))
    write('audit-'+stage, audit)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=('check','k20','primary','controls','depth','counter','probe'))
    p.add_argument('--root', type=Path, default=Path('experiments/mosaic6/results'))
    p.add_argument('--out', type=Path, default=Path('scratch/independent'))
    p.add_argument('--lock', type=Path)
    p.add_argument('--schedule', type=Path)
    p.add_argument('--split', type=Path, default=Path('docs/mosaic5/splits.json'))
    p.add_argument('--plans', nargs='+')
    args = p.parse_args()
    args.lock = args.lock or args.root/'lock.json'
    args.schedule = args.schedule or args.root/'schedule.zip'
    batch(args)


if __name__ == '__main__':
    main()

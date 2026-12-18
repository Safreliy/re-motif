"""Freeze selected pairs, verify dev reload, then evaluate sealed exactly once."""
import argparse
import hashlib
import json
import math
import re
import os
import sys
from pathlib import Path

import numpy as np

from .validate import unpack
from .splits import check
from .stream import receive

PINS = json.loads(Path(__file__).with_name('pins.json').read_bytes())


def require(value, message):
    if not value:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def write(path, obj):
    import shutil
    if shutil.disk_usage(path.parent).free < (10 << 30) + (4 << 20):
        raise OSError('10 GiB reserve')
    with path.open('x', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, allow_nan=False, indent=2)


def model_record(runs, run, streamed):
    root = runs/run
    args = json.loads((root/'args.json').read_bytes())
    r = json.loads((root/'result.json').read_bytes())
    unpack(r['dev'], 'dev')
    for k in ('train.bin', 'dev.bin', 'dev.idx', 'tokenizer.json'):
        require(r['files'][k] == PINS['files'][k], k)
    require(re.fullmatch('[0-9a-f]{64}', r['sha256']), run+' SHA')
    if run not in streamed:
        require(r['sha256'] == digest(root/'weights.pt'), run+' weights')
    require(r['seed'] == args['seed'] and r['variant'] == args['variant'], run)
    require(args['batch'] == 16 and args['context'] == 512 and
            r['tokens'] == r['step']*8192, 'budget')
    return dict(args=args, step=r['step'], params=r['params'],
                       sha256=r['sha256'], dev_ppl=r['dev']['ppl'],
                       result_sha256=digest(root/'result.json'))


SEEDS = {'180711', '180712', '180713'}


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def manifest(runs, plan, streamed=()):
    require(set(plan['pairs']) == SEEDS, 'three fresh pairs')
    jobs = plan['jobs']
    order = [run for seed in sorted(SEEDS) for run in
             plan['pairs'][seed][::(-1 if seed == '180712' else 1)]]
    require([j['id'] for j in jobs] == order, 'job order')
    require([r['variant'] for r in plan['recipes']] ==
            [plan['baseline'],plan['candidate']], 'recipe labels')
    models = {}
    recipes = [None, None]
    for seed, pair in plan['pairs'].items():
        require(len(pair) == 2, 'pair size')
        for i, run in enumerate(pair):
            require(re.fullmatch('[A-Za-z0-9_-]+', run) and run not in models, 'run id')
            record = model_record(runs, run, streamed)
            args = record['args']
            require(str(args['seed']) == seed, 'unmatched seed')
            require((args['variant'] == 'narrow') == (i == 0), 'pair order')
            require(args['seconds'] == 420 and args['save'] and not args['dev_docs']
                    and args['device'] == 'cuda' and not args['eval_every']
                    and not args['stop_at'], 'time protocol')
            require([args[k] for k in ('d','heads','hidden','layers')] ==
                    [1024,16,3072,12], 'dimensions')
            require(abs(record['params']/73425920 - 1) <= .01, 'size')
            approved = plan['recipes'][i]
            for key in ('variant', 'lr', 'ffn_lr', 'local_lr'):
                require(args.get(key) == approved.get(key), 'frozen '+key)
            require(not args.get('probe_a') and args['steps'] == 8192, 'step cap')
            job = next(j for j in jobs if j['id'] == run)
            require(args.get('graph',False) == ('--graph' in job['args']), 'graph')
            deterministic = args.get('graph', False) or '--deterministic' in job['args']
            require(args.get('deterministic', False) == deterministic, 'deterministic')
            recipe = {k:v for k,v in args.items() if k not in ('out','seed')}
            if recipes[i] is None:
                recipes[i] = recipe
            require(recipes[i] == recipe, 'changed recipe')
            result = read(runs/run/'result.json')
            require(result.get('deterministic', False) == deterministic and
                    result.get('graph', False) == args.get('graph', False), 'runtime mode')
            if deterministic:
                require(result['workspace'] == ':4096:8', 'workspace')
            require(result['budget_met'] and 420 <= result['seconds'] < math.inf, 'seconds')
            for key in ('init_rest_sha256','stream_sha256'):
                record[key] = result[key]
                require(re.fullmatch('[a-f0-9]{64}', record[key]), key)
                if i:
                    require(models[pair[0]][key] == record[key], key)
            models[run] = record
    require(len(set(streamed)) == len(streamed) and set(streamed) <= models.keys(), 'stdin ids')
    for k in ('graph', 'deterministic', 'log_every', 'data'):
        require(recipes[0].get(k) == recipes[1].get(k), 'asymmetric '+k)
    require(len({r['init_rest_sha256'] for r in models.values()}) == 3, 'seed reuse')
    require(len({r['stream_sha256'] for r in models.values()}) == 1, 'stream changed')
    contrast = {k:plan[k] for k in ('baseline','candidate','pairs')}
    return dict(models=models, contrasts=[contrast], freeze_sha256=digest(runs/'freeze.json'),
                pins_sha256=digest(Path(__file__).with_name('pins.json')))


def verify_scores(root, frozen, sha, split):
    pre = read(root/(split+'-result.json'))
    require(pre['manifest_sha256'] == sha and pre['split'] == split and
            pre['contrasts'] == frozen['contrasts'] and
            pre['scores'].keys() == frozen['models'].keys(), 'score metadata')
    counts = None
    for run, stats in pre['scores'].items():
        n, sums = unpack(stats, split)
        if counts is not None:
            require(np.array_equal(n, counts), 'document order')
        counts = n
        if split == 'dev':
            ref = read(root/run/'result.json')['dev']
            m, expected = unpack(ref, split)
            require(np.array_equal(n, m) and np.allclose(sums, expected, rtol=1e-5, atol=1e-6)
                    and math.isclose(ref['ppl'], stats['ppl'], rel_tol=1e-5), run+' reload')


def evaluate_all(runs, frozen, data, split, sha, buffers):
    modes = {m['args'].get('deterministic', False) for m in frozen['models'].values()}
    require(len(modes) == 1, 'mixed deterministic modes')
    deterministic = modes.pop()
    if deterministic:
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    import torch
    torch.use_deterministic_algorithms(deterministic)
    from mosaic18.train import build_model, evaluate

    for ext in ('.bin', '.idx'):
        require(digest(data/(split+ext)) == PINS['files'][split+ext], split+ext)
    idx = np.fromfile(data/(split+'.idx'), dtype='<i8')
    if split == 'sealed':
        raw = memoryview((data/'sealed.bin').read_bytes())
        hashes = [hashlib.sha256(raw[2*a+2:2*z]).hexdigest() for a,z in zip(idx, idx[1:])]
        require(hashes == PINS['sealed'], 'sealed document order')
    scores = {}
    for run, record in frozen['models'].items():
        args = record['args']
        model = build_model(args['variant'], args['seed'], **{
            k:args[k] for k in ('d','layers','heads','hidden','context')})
        source = buffers.pop(run, runs/run/'weights.pt')
        state = torch.load(source, map_location='cpu', weights_only=True)
        model.load_state_dict(state, strict=True)
        del state, source
        require(sum(p.numel() for p in model.parameters()) == record['params'], run+' params')
        stats = evaluate(model.cuda(), data, split, 16, 512, 'cuda', True)
        del model
        counts, _ = unpack(stats, split)
        require(np.array_equal(counts, np.diff(idx)-1), 'targets')
        if split == 'dev':
            require(math.isclose(stats['ppl'], record['dev_ppl'], rel_tol=1e-5), run+' reload')
        scores[run] = stats
        print(split, run, 'verified', flush=True)
    return dict(manifest_sha256=sha, split=split, scores=scores, contrasts=frozen['contrasts'])


def main():
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['weights','dev','sealed','smoke'])
    p.add_argument('runs', type=Path)
    p.add_argument('source', type=Path)
    p.add_argument('--sha256')
    p.add_argument('--stdin', nargs='+', default=[])
    a = p.parse_args()
    root = a.runs
    path = root/'weights-manifest.json'
    if a.mode == 'smoke':
        require(len(a.stdin) == 1 and re.fullmatch('[A-Za-z0-9_-]+', a.stdin[0]), 'one id')
        run = a.stdin[0]
        models = {run: model_record(root, run, a.stdin)}
        check(a.source, PINS)
        buffers = receive(sys.stdin.buffer, a.stdin, models)
        result = evaluate_all(root, dict(models=models, contrasts=[]), a.source,
                              'dev', None, buffers)
        print(json.dumps(dict(run=run, sha256=models[run]['sha256'],
                              dev_ppl=result['scores'][run]['ppl'])), flush=True)
        return
    plan = read(root/'freeze.json')
    package = plan['package']
    require('mosaic18/train.py' in package, 'missing train.py')
    for name, expected in package.items():
        require(name.startswith('mosaic18/') and '..' not in Path(name).parts and
                ':' not in name and digest(Path(name)) == expected, 'package '+name)
    if a.mode == 'weights':
        require(digest(root/'freeze.json') == a.sha256, 'recipe freeze SHA256')
        write(path, manifest(root, plan, a.stdin))
        print(digest(path))
        return
    require(digest(path) == a.sha256, 'manifest hash')
    frozen = read(path)
    require(frozen == manifest(root, plan, a.stdin), 'changed files')
    buffers = receive(sys.stdin.buffer, a.stdin, frozen['models']) if a.stdin else {}
    if a.mode == 'dev':
        check(a.source, PINS)
    else:
        verify_scores(root, frozen, a.sha256, 'dev')
        require(not (root/'sealed-result.json').exists(), 'already evaluated')
        write(root/'sealed-started.json', dict(manifest_sha256=a.sha256,
              dev_sha256=digest(root/'dev-result.json')))
    write(root/(a.mode+'-result.json'), evaluate_all(root, frozen, a.source, a.mode, a.sha256, buffers))
    verify_scores(root, frozen, a.sha256, a.mode)


if __name__ == '__main__':
    main()

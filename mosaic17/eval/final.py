"""Freeze selected pairs, verify dev reload, then evaluate sealed exactly once."""
import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

from .paired import unpack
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


def manifest(runs, contrasts, streamed=()):
    models = {}
    require(contrasts, 'no comparisons')
    for c in contrasts:
        require(c['pairs'] and c['baseline'] != c['candidate'], 'empty contrast')
        for seed, pair in c['pairs'].items():
            require(len(pair) == len(set(pair)) == 2, 'invalid pair')
            for run in pair:
                require(re.fullmatch('[A-Za-z0-9_-]+', run), 'run id')
                if run not in models:
                    models[run] = model_record(runs, run, streamed)
                require(str(models[run]['args']['seed']) == seed, 'unmatched seed')
    require(len(set(streamed)) == len(streamed) and set(streamed) <= models.keys(), 'stdin ids')
    return dict(models=models, contrasts=contrasts)


def evaluate_all(runs, frozen, data, split, sha, buffers):
    import torch
    from train import build_model, evaluate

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
    p.add_argument('mode', choices=['freeze','dev','sealed','smoke'])
    p.add_argument('runs', type=Path)
    p.add_argument('source', type=Path)
    p.add_argument('--sha256')
    p.add_argument('--stdin', nargs='+', default=[])
    a = p.parse_args()
    root = a.runs
    path = root/'freeze.json'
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
    if a.mode == 'freeze':
        frozen = manifest(root, json.loads(a.source.read_text(encoding='utf-8-sig')), a.stdin)
        write(path, frozen)
        print(digest(path))
        return
    require(digest(path) == a.sha256, 'freeze hash')
    frozen = json.loads(path.read_bytes())
    require(frozen == manifest(root, frozen['contrasts'], a.stdin), 'changed files')
    buffers = receive(sys.stdin.buffer, a.stdin, frozen['models']) if a.stdin else {}
    if a.mode == 'dev':
        check(a.source, PINS)
    else:
        pre = json.loads((root/'dev-result.json').read_bytes())
        require(pre['manifest_sha256'] == a.sha256 and
                pre['scores'].keys() == frozen['models'].keys(), 'dev preflight')
        write(root/'sealed-started.json', dict(manifest_sha256=a.sha256))
    write(root/(a.mode+'-result.json'), evaluate_all(root, frozen, a.source, a.mode, a.sha256, buffers))


if __name__ == '__main__':
    main()

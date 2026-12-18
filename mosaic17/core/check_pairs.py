"""Validate mirrored primary runs. Read only config, metrics, and dev results."""
import argparse
import json
import math
from pathlib import Path

EXPECTED = {
    'train.bin': '430a8e43a19dac958f6472abde8250623fdcfe7e7a357e5b8515bf787813a479',
    'dev.bin': '89d83472cb8db1a979f1921f9f64f066699401742a17a2a1a686442a053c0702',
    'dev.idx': 'd6debf595d118a4ce5bcd0043a788109ffbb13db8150aa44f83456b5c1baf4be',
    'tokenizer.json': '89b98a7f9a842f2ae3dd5881087b0b754becbc89f74e475d06136cf00b7da5e0',
}
VARIANTS = {'narrow': 73425920, 'bank:matrix_gate': 73438208}
SEEDS = range(170701, 170704)


def require(condition, where):
    if not condition:
        raise ValueError(str(where))


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def check_dev(dev, path):
    docs = dev['docs']
    require([x['doc_id'] for x in docs] == list(range(60)), path)
    n = sum(x['tokens'] for x in docs)
    nll = math.fsum(x['nll_sum'] for x in docs)
    require(n == dev['tokens'] == 321863 and math.isclose(nll, dev['nll_sum']), path)
    require(math.isclose(math.exp(nll/n), dev['ppl']), path)


def check(folder):
    args = read(folder/'args.json')
    meta = read(folder/'meta.json')
    variant, seed = args['variant'], args['seed']
    require(meta['files'] == EXPECTED and meta['params'] == VARIANTS[variant], folder)
    require(seed in SEEDS and seed == meta['seed'] and variant == meta['variant'], folder)
    for k, v in dict(lr=.00075, steps=8192, batch=16, context=512, d=1024, layers=12,
                     heads=16, hidden=3072, dev_docs=0, stop_at=0, device='cuda').items():
        require(args[k] == v, (folder, k))
    require(not args.get('seconds'), folder)
    records = [json.loads(s) for s in (folder/'metrics.jsonl').read_text().splitlines()]
    expected = [1, *range(args['log_every'], 8193, args['log_every'])]
    if expected[-1] != 8192:
        expected.append(8192)
    require([r['step'] for r in records] == expected[:len(records)], folder)
    seconds = 0
    for r in records:
        step = r['step']
        f = (step-1)/8192
        factor = min(1, step/409.6) if f < .05 else .55+.45*math.cos(math.pi*(f-.05)/.95)
        require(math.isclose(r['lr'], .00075*factor) and math.isfinite(r['loss']), (folder, step))
        require(seconds < r['seconds'] and math.isfinite(r['seconds']), (folder, step))
        seconds = r['seconds']
        require(math.isclose(r['tok_s'], step*8192/seconds), (folder, step))
    for path in folder.glob('dev_*.json'):
        check_dev(read(path), path)
    complete = (folder/'result.json').exists()
    if complete:
        result = read(folder/'result.json')
        require(result['step'] == step == 8192 and result['tokens'] == 67108864, folder)
        require(seconds == result['seconds'] and result['files'] == EXPECTED, folder)
        check_dev(result['dev'], folder)
    print(folder.name, variant, seed, records[-1]['step'], 'complete' if complete else 'partial')
    return (variant, seed) if complete else None


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('folders', nargs='+', type=Path)
    p.add_argument('--partial', action='store_true', help='Allow incomplete cohort')
    args = p.parse_args()
    found = [check(folder) for folder in args.folders]
    if not args.partial:
        require(len(found) == 6 and set(found) == {(v,s) for v in VARIANTS for s in SEEDS},
                'Expected six distinct complete primary runs')

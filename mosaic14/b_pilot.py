"""Recompute pilot contrasts and verify probe correspondence to the dev prefix."""
import argparse
import json
from pathlib import Path

import numpy as np
if __package__:
    from .b_summary import paired, summarize, validate_reference
else:
    from b_summary import paired, summarize, validate_reference


def compare(paths, seed, lr, steps, mixed):
    """Explicitly paired at a shared LR. No automatic selection across runs."""
    runs = {}
    for name, directory in zip(('hier_both', mixed, 'b_aligned_mixed'), paths):
        path = directory / 'metrics.jsonl'
        events = list(map(json.loads,path.read_text(encoding='utf8').splitlines()))
        first, last = events[0], events[-1]
        if first['event'] != 'start' or last['event'] != 'end' or last['step'] != steps:
            raise ValueError('unfinished run')
        cfg = first['config']
        if (cfg['seed'],cfg['batch'],cfg['lr'],cfg['steps']) != (seed,32,lr,steps):
            raise ValueError('unexpected config')
        model = cfg['model']
        options = model.get('options',{})
        if (model['kind'] != ('hier' if name=='hier_both' else 'hetero')
                or options.get('hetero_mode','mixed') != 'mixed'
                or options.get('align_channels',False) != (name=='b_aligned_mixed')
                or cfg.get('wall_s') or cfg.get('dev_docs') or cfg.get('seq',256) != 256):
            raise ValueError('wrong variant or protocol')
        dev, = [e for e in events if e['event']=='dev' and e['step']==steps]
        if dev['tokens'] != steps*8192 or dev['n_tokens'] != 321863:
            raise ValueError('different budget')
        layout = [(d['id'],d['n_tokens']) for d in dev['docs']]
        match = (first['data_sha256'],first['budget'],first['graph']['routes'],layout)
        match += ({k:v for k,v in model.items() if k not in ('kind','options')},
                  cfg.get('wd',.1),cfg.get('warmup',max(1,steps//20)),cfg.get('bf16',True))
        if not runs:
            baseline = match
        if match != baseline:
            raise ValueError('run mismatch')
        if name==mixed:
            pilot = first
        runs[name] = dev

    draws = np.random.default_rng(14223).integers(len(layout),size=(4096,len(layout)))
    comparisons = {}
    for a,b in [(mixed,'hier_both'), ('b_aligned_mixed','hier_both'),
                ('b_aligned_mixed',mixed)]:
        comparisons[a+'_vs_'+b] = paired(runs[a]['docs'],runs[b]['docs'],draws)
    return comparisons, pilot, runs[mixed]


def run(root):
    names = ('hier_both', 'b_pilot', 'b_aligned_mixed')
    paths = [root / (name+'_223') for name in names]
    comparisons, pilot, dev = compare(paths, 223, .003, 512, 'b_pilot')
    raw = json.loads((root/'b_probe_223.json').read_text(encoding='utf8'))
    validate_reference(raw, pilot, dev)
    return dict(comparisons=comparisons, probe=summarize(raw))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('raw', type=Path)
    parser.add_argument('--long',nargs=3,metavar=('HIER','MIXED','ALIGNED'))
    parser.add_argument('--seed',type=int)
    parser.add_argument('--lr',type=float,choices=[.0015,.003])
    args = parser.parse_args()
    if args.long:
        if args.seed is None or args.lr is None:
            parser.error('--long requires --seed and --lr')
        comparisons, _, _ = compare([args.raw/d for d in args.long],
                                     args.seed,args.lr,4096,'b_mixed')
        result = dict(seed=args.seed,lr=args.lr,runs=args.long,comparisons=comparisons)
    else:
        result = run(args.raw)
    print(json.dumps(result, indent=2, allow_nan=False))

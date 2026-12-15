"""Replay sustained throughput, energy counters and integrated GPU telemetry in D8E."""
import argparse
import json
from pathlib import Path
from statistics import mean, median

from .bank import read
from .paired import digest
from .speed import expect, timing
from .telemetry import integrate, series


def windowed(folder, reported=None, stage="d8e", hashes=None):
    data = series(folder / 'power.csv', 3)
    path = folder / stage
    config = read(path / 'config.json')['args']
    reference = read(reported) if isinstance(reported, Path) else reported
    expected = None if reference is None else {row['source']: row for row in reference}
    windows, by_method, tokens = [], {}, set()
    for method in config['variants']:
        samples = []
        for repeat in range(config['rounds']):
            file = path / (method + (f'.r{repeat}' if repeat else '') + '.json')
            record = read(file)
            if method == 'bias' and hashes is not None:
                recipe = record['recipe']
                if hashes[recipe['file']] != recipe['sha256']:
                    raise ValueError('energy benchmark used another mask')
            t = record['large']
            timing(t)
            timing(record['single'])
            tokens.add(t['tokens_sha256'])
            n = t['batch'] * t['throughput_steps']
            if (n < 1 or t['throughput_s'] < config['steady'] or t['length'] != 48
                    or t['batch'] != config['batch'] or t['energy_source'] != 'nvmlDeviceGetTotalEnergyConsumption'):
                raise ValueError('unexpected steady profile')
            start, stop = t['start_unix'], t['end_unix']
            if abs(stop - start - t['throughput_s']) > .05:
                raise ValueError('timing window mismatch')
            measured = integrate(data, start, stop)
            if measured['max_gap'] > 5.:
                raise ValueError('missing power sample')
            counter_j = (t['board_end_mJ'] - t['board_start_mJ']) / 1000
            v = dict(qps=n / t['throughput_s'], smi_J_1k=measured['joules'] * 1000 / n,
                     nvml_J_1k=counter_j * 1000 / n, watts=measured['watts'], seconds=stop-start)
            if expected is not None:
                for key, value in v.items():
                    expect(value, expected[file.name][key], key)
            v.update(source=file.name, queries=n, observations=measured['intervals']-1,
                     nvml_W=counter_j / (stop-start), max_gap=measured['max_gap'],
                     peak=t['peak_alloc_bytes'], reserved=t['peak_reserved_bytes'], live=t['live_bytes'], state=t['state_bytes'],
                     p50=record['single']['p50_ms'], p95=record['single']['p95_ms'])
            windows.append((start,stop,method))
            samples.append(v)
        by_method[method] = dict(samples=samples, **{
            key: mean(v[key] for v in samples)
            for key in ('qps', 'smi_J_1k', 'nvml_J_1k', 'watts', 'nvml_W', 'p50', 'p95')})
    windows.sort()
    if (len(tokens) != 1 or (expected is not None and len(windows) != len(expected))
            or any(prev[1] > curr[0] for prev,curr in zip(windows,windows[1:]))):
        raise ValueError('overlap or token mismatch')
    return dict(order=[r[2] for r in windows], tokens=tokens.pop(), sha256=digest(folder / 'power.csv'),
                variants=by_method)


def across_seeds(first, extra, hashes):
    """Recompute the two within-seed ratios, then their medians."""
    ref = read(extra / 'energy_B32.json')
    result = {}
    for seed in ('17', '18', '19'):
        path, stage = (first, 'd8e') if seed == '17' else (extra, f'd8extra/s{seed}.L48')
        expected = ref['per_seed'][seed]
        report = windowed(path, expected['windows'], stage, hashes)
        rows = report['variants']
        for key, metrics in expected['means'].items():
            for field, target in metrics.items():
                actual = rows[key][field.removeprefix('single_').removesuffix('_ms')]
                expect(actual, target, key)
        report['ratios'] = {}
        for ratio, field in [('qps_ratio', 'qps'), ('energy_ratio', 'nvml_J_1k')]:
            v = rows['bias'][field] / rows['fp16'][field]
            expect(v, expected['ratios']['bias'][ratio], ratio)
            report['ratios'][ratio] = v
        result[seed] = report
    med = {}
    for name, target in ref['median_ratio'].items():
        med[name] = median(r['ratios'][name] for r in result.values())
        expect(med[name], target, name)
    return dict(ratios=med, by_seed=result)


REPEAT_PLAN = "92f71d3c5f1599e4a45b8ddcf7d074d37ca37489485e182ac3d4d2fcb66b8a7f"


def schedule(plan, lock):
    """The train-only reproducibility runs cannot change the registered choices."""
    if digest(plan) != REPEAT_PLAN:
        raise ValueError("changed order or purpose of energy repeats")
    spec = read(plan)
    expected = [('D',seed) for seed in (17,18,19)]
    expected.extend((domain,seed) for seed in (17,18,19) for domain in ('pg','fiqa'))
    for i, (job, (tag,seed)) in enumerate(zip(spec['jobs'], expected, strict=True)):
        mask = f'd8b/s{seed}.L48/adaptivekd-43.75.mask.pt'
        paths = {'data/pg/train.jsonl', 'data/fiqa/train.jsonl', mask}
        if tag != 'D':
            prefix = 'ce/pg5r/both_contrast' if tag=='pg' else 'ce/fiqa12/axes'
            paths.add(f'{prefix}.{seed+64}.pt')
        if (job['id'] != f"W{i:02d}_{tag}_{seed}" or job['first_steady'] != (i<5)
                or {key:lock['files'][key] for key in paths} != job['sha256']):
            raise ValueError('unexpected repeat input')
    return spec['jobs']


def cycle(folder, stage, job, *, batch=32):
    """Check a complete paired run, allowing an earlier 4-way D8E control."""
    path = folder / stage
    cfg = read(path / 'config.json')['args']
    mask, = [k for k in job['sha256'] if k.endswith('.mask.pt')]
    card = next((k for k in job['sha256'] if k.startswith('ce/')),None)
    if (cfg['seed']!=job['seed'] or cfg['batch']!=batch or cfg['length']!=48
            or cfg['steady'] < 60 or cfg['warmup']<20 or cfg['rounds']!=2
            or cfg['map']!=card or cfg['texts']!=['data/pg/train.jsonl','data/fiqa/train.jsonl']
            or (card and not cfg['overlay'])):
        raise ValueError('unexpected runtime configuration')
    for source in ('fp16','bias'):
        for suffix in ('', '.r1'):
            info = read(path / f'{source}{suffix}.json')
            if (info.get('map_sha256')!=job['sha256'].get(card) or info['dtype']!='torch.float16'
                    or info['attention']!='sdpa' or not info['graph'] or info['variant']!=source):
                raise ValueError('changed encoder or map')
            if source=='bias' and info['recipe']['file']!=mask:
                raise ValueError('changed D8b mask')
    result = windowed(folder, stage=stage, hashes=job['sha256'])
    if [key for key in result['order'] if key in ('fp16','bias')] != ['fp16','bias','bias','fp16']:
        raise ValueError('unbalanced run order')
    full, compact = (result['variants'][k] for k in ('fp16','bias'))
    result['ratios']={k:compact[k]/full[k] for k in ['qps','nvml_J_1k','smi_J_1k']}
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('reported', type=Path)
    print(json.dumps(windowed(**vars(parser.parse_args())), indent=2))

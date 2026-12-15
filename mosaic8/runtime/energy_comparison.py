"""Compare FP16 with shared pruned FFN, preserving seed, order, batch and latency."""
import argparse
import json
from pathlib import Path
from statistics import mean, median

from .verify_energy import summarize


def compare(folder, telemetry):
    windows = summarize(folder, telemetry)
    data = {}
    for record in windows:
        source = json.loads((folder/record['source']).read_text(encoding='utf8'))
        variant = source['variant']
        perf = source['large']
        if not (source['graph'] and perf['length']==48 and perf['warmup']>=20):
            raise ValueError('wrong performance configuration')
        if record['nvml_J_1k'] is None:
            raise ValueError('no energy counter')
        record.update(variant=variant,round=source['round'],batch=perf['batch'],
                      distinct_batches=perf['distinct_batches'],tokens_sha256=perf['tokens_sha256'],
                      single_p50_ms=source['single']['p50_ms'],single_p95_ms=source['single']['p95_ms'])
        data.setdefault(variant,[]).append(record)
    if not {'fp16','bias'} <= set(data):
        raise ValueError('missing reference')
    if len({w['batch'] for w in windows})!=1:
        raise ValueError('mixed batch sizes')
    paired = {}
    for name,items in data.items():
        if [r['round'] for r in items]!=[0,1]:
            raise ValueError('expected forward then reverse')
        paired[name]={k:mean(r[k] for r in items) for k in (
            'qps','nvml_J_1k','smi_J_1k','single_p50_ms','single_p95_ms')}
    if not data['fp16'][0]['start'] < data['bias'][0]['start'] < data['bias'][1]['start'] < data['fp16'][1]['start']:
        raise ValueError('order is not balanced')
    effects={name:dict(qps_ratio=paired[name]['qps']/paired['fp16']['qps'],
                       energy_ratio=paired[name]['nvml_J_1k']/paired['fp16']['nvml_J_1k'])
             for name in paired if name!='fp16'}
    return dict(batch=windows[0]['batch'],windows=windows,means=paired,ratios=effects)


def combine(inputs):
    by_seed={tag:compare(directory,power) for tag,directory,power in inputs}
    if len(by_seed)!=len(inputs) or len({v['batch'] for v in by_seed.values()})!=1:
        raise ValueError('must match batch and have unique seeds')
    combined={k:median(row['ratios']['bias'][k] for row in by_seed.values())
              for k in ('qps_ratio','energy_ratio')}
    return dict(per_seed=by_seed,median_ratio=combined)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',nargs=3,action='append',required=True,metavar=('SEED','DIR','POWER'))
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    result=combine([(seed,Path(directory),Path(power)) for seed,directory,power in args.run])
    args.out.write_text(json.dumps(result,indent=2),encoding='utf8')
    print(result['median_ratio'])

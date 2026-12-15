"""Audit declared train-only ABBA repetitions against original throughput windows."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
from .energy import cycle, schedule, expect, digest, read


def compare(directory, original, report, plan, frozen, start, stop):
    jobs = schedule(plan, read(frozen))[start:stop]
    results = {}
    for job, row in zip(jobs, read(report), strict=True):
        if row['job'] != job['id']:
            raise ValueError('changed run order')
        stage = job['argv'][job['argv'].index('--out')+1]
        new = cycle(directory,stage,job)
        if new['order'] != ['fp16','bias','bias','fp16']:
            raise ValueError('unexpected order')
        reported = {v['source']:v for v in row['repeat']['windows']}
        if len(reported)!=4:
            raise ValueError('missing summary')
        prior = {}
        restored = []
        for source in ('fp16','bias'):
            current = new['variants'][source]
            for sample in current['samples']:
                ref = reported[sample['source']]
                if ref['tokens_sha256'] != new['tokens']:
                    raise ValueError('incorrect summary tokens')
                for k in ('qps','nvml_J_1k','smi_J_1k','watts','queries'):
                    expect(sample[k],ref[k],k)
            data = []
            for suffix in (['','.r1'] if job['first_steady'] else ['']):
                path = job['first']+'/'+source+suffix+'.json'
                ref, = [s for s in row['first'] if s['path']==path]
                if digest(original/path)!=ref['sha256']:
                    # Git stores LF for the D14 JSON committed from the Windows runner.
                    b = (original/path).read_bytes()
                    if (job['first_steady'] or b'\r' in b or
                            hashlib.sha256(b.replace(b'\n',b'\r\n')).hexdigest()!=ref['sha256']):
                        raise ValueError('source file hash '+path)
                    restored.append(path)
                record = read(original/path)
                t = record['large']
                if t['tokens_sha256'] != new['tokens'] or ref['tokens_sha256'] != new['tokens']:
                    raise ValueError('different inputs')
                if source=='bias' and job['sha256'][record['recipe']['file']]!=record['recipe']['sha256']:
                    raise ValueError('different mask')
                if record.get('map_sha256')!=next((v for k,v in job['sha256'].items() if k.startswith('ce/')),None):
                    raise ValueError('different map')
                n = t['batch'] * t['throughput_steps']
                rates = {'qps':n/t['throughput_s']}
                if job['first_steady']:
                    if t['throughput_s']<60:
                        raise ValueError('short reference window')
                    rates['nvml_J_1k'] = (t['board_end_mJ']-t['board_start_mJ'])/n
                for k in rates:
                    expect(rates[k],ref[k],path)
                data.append(rates)
            prior[source]={k:median(r[k] for r in data) for k in data[0]}
        prior['ratios']={k:prior['bias'][k]/prior['fp16'][k] for k in prior['fp16']}
        results[job['id']] = dict(first=prior,repeat=new)
        if restored:
            results[job['id']]['windows_crlf'] = restored
    return results


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('directory','original','report','plan','frozen'):
        parser.add_argument(key,type=Path)
    parser.add_argument('--start',type=int,default=0)
    parser.add_argument('--stop',type=int,default=3)
    print(json.dumps(compare(**vars(parser.parse_args())),indent=2))

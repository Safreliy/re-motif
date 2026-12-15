"""Independently integrate nvidia-smi and cross-check the NVML process records."""
from pathlib import Path
from datetime import datetime, timezone, timedelta
import argparse
import csv
import json
from .energy import integrate


def summarize(directory, telemetry, offset=3):
    zone=timezone(timedelta(hours=offset))
    samples=[]
    with telemetry.open(encoding='utf8') as f:
        for row in csv.reader(f):
            if len(row)!=5 or row[3].strip()=='N/A':
                continue
            t=datetime.strptime(row[0],'%Y/%m/%d %H:%M:%S.%f').replace(tzinfo=zone)
            samples.append((t.timestamp(),float(row[3])))
    records=[]
    tokens=set()
    for p in sorted(directory.glob('*.json')):
        obj=json.loads(p.read_text(encoding='utf8'))
        if 'large' not in obj: continue
        r=obj['large']
        tokens.add((r['tokens_sha256'],obj['single']['tokens_sha256']))
        t0,t1=r['start_unix'],r['end_unix']
        if not t1-t0>=60 or abs(t1-t0-r['throughput_s'])>.5:
            raise ValueError('short or mismatched throughput window: '+str(p))
        n=r['batch']*r['throughput_steps']
        if abs(n/r['throughput_s']-r['queries_per_s'])>.01:
            raise ValueError('rate mismatch')
        q=integrate(samples,t0,t1)
        estimate=q['joules']*1000/n
        nvml=r['board_J_1k']
        if nvml is not None:
            mJ=r['board_end_mJ']-r['board_start_mJ']
            if abs(mJ/n-nvml)>1e-6: raise ValueError('counter mismatch')
        records.append(dict(source=p.name,window_s=t1-t0,queries=n,start=t0,
                            qps=r['queries_per_s'],smi_J_1k=estimate,nvml_J_1k=nvml,
                            relative_difference=estimate/nvml-1 if nvml else None,
                            **q))
    if len(tokens)!=1: raise ValueError('unmatched inputs')
    return sorted(records,key=lambda x:x['start'])


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--directory',type=Path,default=Path('d8e'))
    ap.add_argument('--telemetry',type=Path,default=Path('power.csv'))
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    rows=summarize(args.directory,args.telemetry)
    if len(rows)!=8: raise ValueError('expected four models × two rounds')
    args.out.write_text(json.dumps(rows,indent=2),encoding='utf8')

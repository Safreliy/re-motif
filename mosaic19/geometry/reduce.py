"""Reduce mirrored pilot CSVs without access to model, documents or GPU."""
import csv
import json
import math
import statistics
import sys
from pathlib import Path


def corr(xs,ys):
    if len(set(xs))<2 or len(set(ys))<2:
        return None
    return statistics.correlation(xs,ys)


def report(path):
    with path.open(encoding='utf8') as f:
        rows = list(csv.DictReader(f))
    output = {}
    for method in sorted({r['method'] for r in rows}):
        part = [r for r in rows if r['method']==method]
        part.sort(key=lambda r: (float(r['cal_rel']),int(r['i'])))
        def values(col):
            return [float(r[col]) for r in part]
        dev = values('dev_rel')
        raw = [math.degrees(math.acos(min(1,max(-1,c)))) for c in values('raw_cos')]
        aligned = values('aligned_deg')
        counts = {}
        for cut in (.1,.25,.5,.75,.9):
            used = set()
            passed = 0
            for row in part:
                if float(row['cal_rel'])>cut:
                    break
                pair = {row['i'],row['j']}
                if not used.intersection(pair):
                    used.update(pair)
                    passed += float(row['dev_rel'])<=cut
            counts[str(cut)] = [len(used)//2,passed]
        output[method] = dict(disjoint=counts,n=len(part),raw_deg=statistics.median(raw),
            aligned_deg=statistics.median(aligned),dev_median=statistics.median(dev),
            corr_raw_dev=corr(raw,dev),corr_aligned_dev=corr(aligned,dev),
            corr_cal_dev=corr(values('cal_rel'),dev),corr_co_dev=corr(values('co'),dev),
            corr_gate_near_dev=corr(values('gate_near'),dev),
            corr_freq_dev=corr(values('n_i'),dev))
    return output


if __name__=='__main__':
    print(json.dumps({p.name:report(p) for p in map(Path,sys.argv[1:])},indent=2,allow_nan=False))

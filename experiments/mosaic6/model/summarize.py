"""Summarize development-only counterfactuals, never treating logit repeats as seeds."""
import argparse
import collections
import gzip
import json
from pathlib import Path
from statistics import mean


def group(rows):
    groups = collections.defaultdict(list)
    seen = set()
    for r in rows:
        key = (r['name'].split('/')[0],r['recipe'],r['inner'],r['k'])
        token = key+(r['seed'],r['order'])
        if token in seen or r['task'] not in ('c10','c11'):
            raise ValueError(token)
        seen.add(token)
        groups[key].append(r)
    return groups


def summary(rows):
    for key,z in sorted(group(rows).items()):
        out = dict(plan=key[0],recipe=key[1],inner=key[2],k=key[3],n=len(z))
        fields = ('current','bn','norm','bank','filters')
        if 'inherited_sites' in z[0]:
            fields = ('fixed','refit')
            out['inherited'] = sum(bool(r['inherited_sites']) for r in z)
            out['sites'] = sum(r['inherited_sites'] for r in z)
            for name in fields:
                out['changes_'+name] = sum(r['changes_'+name] for r in z)
        for name in fields:
            delta = [r['original']-r[name] for r in z]
            out['delta_'+name] = round(mean(delta),6)
        yield out


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('files',type=Path,nargs='+')
    args = parser.parse_args()
    for path in args.files:
        raw = path.read_bytes()
        if raw[:2]==b'\x1f\x8b':
            raw = gzip.decompress(raw)
        for result in summary(json.loads(raw)):
            print(json.dumps(result,sort_keys=True,separators=(',',':')))

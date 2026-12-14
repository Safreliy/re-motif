"""Rebuild the validation ranking. Supply only complete validation logs."""
import sys
from collections import defaultdict
from pathlib import Path

from .audit import summarize


def scores(files):
    groups = summarize(files)
    results = defaultdict(dict)
    for g in groups:
        assert g['phase']=='val' and (g['W'],g['L'])==(16,4)
        name = (g['geometry'],g['address'],g['k'])
        key = g['method'], g['scale'], name, g['map_bits'], g['bank_bits']
        results[key][g['family']] = g['mean']
    return sorted(((v['local']+v['remote'])/2,m,b,name,method,scale,
                   v['local'],v['remote'])
                  for (method,scale,name,m,b),v in results.items())


def main():
    rows = scores(list(map(Path, sys.argv[1:])))
    for score,m,b,name,method,scale,local,remote in rows:
        print(f'{score:.7f} {m:4} {b:6} {name!s:24} {method:10} {scale:5} {local:.7f} {remote:.7f}')
    base = ('B','tile',16)
    ranked = [(name,m) for _,m,_,name,method,scale,*_ in rows
              if name!=base and method=='transfer' and scale==1]
    if not ranked:
        return
    primary = next(name for name,m in ranked if m<=480)
    secondary = next(name for name,m in ranked if m<=960 and name!=primary)
    print('Ranking at ×1:',primary,secondary)
    for name in (primary,secondary,base):
        for method in ('transfer','random'):
            trials = [(score,scale) for score,_,_,n,me,scale,*_ in rows if (n,me)==(name,method)]
            if sorted(s for _,s in trials)==[.25,.5,1.]:
                print(name,method,'minimum (score, scale)',min(trials))


if __name__ == '__main__':
    main()

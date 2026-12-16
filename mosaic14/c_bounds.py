"""Possible last switch steps consistent with aggregate counts, ignoring unknown past scores."""
import argparse
import json
from itertools import combinations
from pathlib import Path

if __package__:
    from .c_summary import audit
else:
    from c_summary import audit


def possible(start, final):
    if final['mode'] != 'slow':
        raise ValueError("only independent binary choices")
    steps = final['steps']
    # A probe after step t takes effect on training step t+1.
    boundaries = range(final['warmup'], min(steps,final['freeze']),final['interval'])
    if len(boundaries)>20:
        raise ValueError("enumeration limited to 20 decisions")
    groups = {}
    for layer, row in enumerate(final['candidates']):
        groups.setdefault(tuple(row[:2]), []).append(layer)
    result = {}
    overall = {0}
    for (a,b), layers in groups.items():
        target = final['train_calls'][a]
        totals = {0:{0}}
        for layer in layers:
            durations = {}
            for flips in combinations(boundaries, final['switches'][layer]):
                used = start['routes'][layer][0] == a
                count = prev = 0
                for end in flips:
                    if used:
                        count += end-prev
                    used = not used
                    prev = end
                if used:
                    count += steps-prev
                if used != (final['routes'][layer][0] == a):
                    continue
                durations.setdefault(count,set()).add(flips[-1]+1 if flips else 0)
            new = {}
            for prior, lasts in totals.items():
                for count, changes in durations.items():
                    if prior + count <= target:
                        new.setdefault(prior+count,set()).update(
                            max(x,y) for x in lasts for y in changes)
            totals = new
        if not totals.get(target):
            raise ValueError("impossible usage/switch counts")
        result[f"{a}/{b}"] = sorted(totals[target])
        overall = {max(x,y) for x in overall for y in totals[target]}
    return dict(groups=result, overall=sorted(overall), last_allowed=boundaries[-1]+1 if boundaries else 0)


def report(path):
    verified = audit(path)
    rows = list(map(json.loads,path.read_bytes().splitlines()))
    return dict(run=verified['run'], missing=[i for i,n in enumerate(verified['live']) if n==0],
                switches=verified['switches'], **possible(rows[0]['graph'],rows[-1]['graph']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('logs', nargs='+', type=Path)
    for p in parser.parse_args().logs:
        print(json.dumps(report(p)))

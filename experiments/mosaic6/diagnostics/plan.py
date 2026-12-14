"""Form a small, fixed post-training panel using only frozen job definitions."""
import argparse
import json
from pathlib import Path


def select(jobs, order=0, seed=0):
    """Seed 0, K20, first order, plus last paired resets and N external."""
    seen, selected = set(), []
    eligible = [j for j in jobs if j['k']==20 and j['phase']=='test' and j['seed']==seed
                and j['method']=='growth' and j['order'] in (-1,order)]
    last = {j['task'] for j in eligible if j['order']==order and j['pos']==8}
    if len(last)!=1:
        raise ValueError('need a complete eight-task panel')
    for j in eligible:
        reset = j['mode']=='reset'
        linear = j['inner']=='identity'
        task = j['task']
        if reset and task not in last:
            continue
        if not reset and linear and task=='c10all':
            continue
        index = ('L' if linear else 'N')+('R' if reset else 'C')
        key = (index, 8 if reset else j['pos'])
        if key in seen:
            raise ValueError('duplicate cell '+str(key))
        seen.add(key)
        selected.append((key,dict(path=j['name']+'.pt',task=task,full=True,trace=True)))
    expected = {('LR',8),('NR',8),('NC',9)}|{(m,i) for m in ('LC','NC') for i in range(1,9)}
    if seen!=expected:
        raise ValueError('panel differs from expected '+str(seen^expected))
    return dict(entry='diagnose.py',jobs=[j for k,j in sorted(selected)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('plans',nargs='+',type=Path)
    parser.add_argument('--out',required=True,type=Path)
    args = parser.parse_args()
    jobs = [j for p in args.plans for j in json.loads(p.read_bytes())['jobs']]
    payload = json.dumps(select(jobs),indent=1).encode()
    if args.out.exists() and args.out.read_bytes()!=payload:
        raise ValueError('refusing to replace a different panel')
    args.out.write_bytes(payload)


if __name__=='__main__':
    main()

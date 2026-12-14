"""Compare subsets of actually evaluated proposals, conditional on the current stage."""
from collections import defaultdict
import json
from pathlib import Path
import sys

from audit_factory import generations
from audit_splits import require


def gain(row):
    return 0. if row is None else row['previous']['ce']-row['ce']-1e-6*row['bits']


def choose(rows):
    winner=max(rows,key=gain)
    return winner if gain(winner)>0 else None


def action(row):
    if row is None:
        return None
    return (row['from_port'],row['start'],row['index']%4>=2,row['defs'])


def compare(root):
    results=defaultdict(list)
    files=sorted(root.glob('s_*.json'))
    require(len(files)==20, 'b50 inventory')
    for path in files:
        job=json.loads(path.read_bytes())
        arm=('spatial_' if job['spatial'] else 'local_')+('growth' if job['growth'] else 'static')
        generations(job['lineage'])
        for gen in job['lineage']:
            for s in range(3):
                trials=gen['trials'][4*s:4*s+4]
                original=choose(trials)
                require([r for r in trials if r['accepted']]==([original] if original else []),'original choice')
                for shift,subset in enumerate(('even','odd')):
                    reduced=choose(trials[shift::2])
                    require(gain(reduced)<=gain(original), 'subset cannot dominate')
                    results[arm,subset].append(dict(
                        bank=job['bank'],generation=gen['generation'],stage=s,
                        full=original['index'] if original else None,
                        reduced=reduced['index'] if reduced else None,
                        action_changed=action(original)!=action(reduced),
                        full_gain=gain(original),reduced_gain=gain(reduced)))
    out={}
    for (arm,subset),rows in sorted(results.items()):
        require(len(rows)==30,arm)
        full=sum(x['full_gain'] for x in rows)
        reduced=sum(x['reduced_gain'] for x in rows)
        out.setdefault(arm,{})[subset]=dict(stages=len(rows),
            id_changes=sum(x['full']!=x['reduced'] for x in rows),
            action_changes=sum(x['action_changed'] for x in rows),
            accepts=sum(x['reduced'] is not None for x in rows),
            accept_to_reject=sum(x['full'] is not None and x['reduced'] is None for x in rows),
            reject_to_accept=sum(x['full'] is None and x['reduced'] is not None for x in rows),
            full_gain_sum=full,reduced_gain_sum=reduced,mean_gain_loss=(full-reduced)/len(rows),
            changes=[x for x in rows if x['full']!=x['reduced']])
    return out


if __name__=='__main__':
    print(json.dumps(compare(Path(sys.argv[1])),indent=2))

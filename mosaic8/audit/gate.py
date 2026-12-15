"""Final check of the published pre-test manifest, without reading any labels."""
import argparse
import json
from pathlib import Path
import shlex

from .bank import read
from .confirmatory import lock_record
from .ce_plan import review
from .d_scores import verify_plan
from .paired import digest
from .registration import inspect, REFERENCES
from .selection import check


def gate(path, published_sha, plans, inventory, dplan):
    frozen = lock_record(path, published_sha)
    proof = inspect(frozen, read(REFERENCES))
    ce = review(plans, read(inventory), frozen)
    if ce != read(REFERENCES.parent/'ce_approved.json'):
        raise ValueError('C/E selection changed since preflight')
    plan = read(dplan)
    if digest(dplan) != frozen['files']['d_selection.json']:
        raise ValueError('wrong D plan file')
    configs, pairs, expected = verify_plan(plan, frozen)
    selection = read(REFERENCES.parent/'selection.json')
    commands = frozen['sections']['rebuild_selection']['commands']
    wanted = set()
    for domain in ('pg','fiqa'):
        for role in ('address','lora'):
            selected = selection[domain]['selection'][role]
            active = ce['primary'][domain][role]
            for field in ('ndcg10','recall50','sd_ndcg10','bytes'):
                check(selected[field],active[field],field)
            paths = [f"{selected['run']}/{selected['stem']}.{i}.pt" for i in (81,82,83)]
            if active['maps'] != paths:
                raise ValueError('winner changed')
            for file in paths:
                wanted.add(('python', '-m', 'mosaic8.search.reindex','--map',file,'--domain',domain,
                            '--out','rebuild/'+active['id'],'--splits','test',
                            '--rebuilt-root','cache/test-rebuilt'))
    if len(commands)!=12 or {tuple(shlex.split(c)) for c in commands}!=wanted:
        raise ValueError('inconsistent re-indexing schedule')
    return dict(sha256=published_sha, registration=proof,
                ce=dict(files=ce['files'],steps=ce['steps']+2,primary=ce['primary']),
                d=dict(primary=plan['primary'],variants=len(configs),pairs=len(pairs),inputs=len(expected),
                       runs=sum(len(v['records']) for v in configs.values())),
                rebuild=len(wanted))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('path',type=Path)
    ap.add_argument('--published-sha',required=True)
    ap.add_argument('--plans',type=Path,default=Path('mosaic8/train/plans'))
    ap.add_argument('--inventory',type=Path,default=Path('mosaic8/train/results/q2_inventory.json'))
    ap.add_argument('--dplan',type=Path,default=Path('mosaic8/inference/d_selection.json'))
    print(json.dumps(gate(**vars(ap.parse_args())),indent=2))

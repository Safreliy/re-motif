"""Read the standalone NM4 archive and recompute all train-pair predictions."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

import data
import export
import graph_fold
import replay


def decode(z,row,numpy=True):
    blobs = []
    for key in ('shared','task_sha'):
        content = z.read(row[key]+'.nm4')
        assert sha256(content).hexdigest()==row[key]
        blobs.append(content)
    return export.decode(*blobs,numpy=numpy)


def rerun(log,docs,outputs,archive):
    manifest = json.loads((docs/'manifest.json').read_text())['tasks']
    plan = graph_fold.read_plan(manifest,docs/'source_fold.json')
    raw = {r['checkpoint']:r for r in map(json.loads,log.read_text().splitlines())
           if r['method']!='deep_source'}
    rows = [json.loads(s) for s in (outputs/'graph_deep_maps.jsonl').read_text().splitlines()]
    assert len(raw)==len(rows)==1200
    train = data.read(archive,'c100')[0]['train']
    inputs = {name:train[np.asarray(spec['query']).reshape(-1)] for name,spec in plan['tasks'].items()}
    labels = np.repeat(np.arange(5),240)
    mismatches = []
    per_group = {}
    with ZipFile(outputs/'graph_deep_models.zip') as z:
        for i,a in enumerate(rows):
            task = a['task']
            r = raw.pop(a['checkpoint'])
            assert r['task']==task and r['query_sha']==plan['tasks'][task]['sha256']['query']
            state = decode(z,a)
            assert state['classes']==manifest[task]['classes']
            _,scores = replay.infer(state,inputs[task],batch=128)
            assert np.isfinite(scores).all()
            y = scores.argmax(1)
            target = np.asarray(r['pred'])
            assert int((labels==target).sum())==r['correct']
            key = ('G' if a['grow'] else 'S')+str(a['rounds'])+'/K'+str(a['k'])
            counts = per_group.setdefault(key,Counter())
            counts.update(maps=1,predictions=len(y),changed=int((target!=y).sum()),
                          gpu_correct=r['correct'],cpu_correct=int((labels==y).sum()))
            for j in np.flatnonzero(y!=target):
                mismatches.append(dict(checkpoint=r['checkpoint'],task=task,index=int(j),
                                       gpu=int(target[j]),cpu=int(y[j]),
                                       margin=float(scores[j,y[j]]-scores[j,target[j]])))
            if (i+1)%100==0:
                print(i+1,'/ 1200, disagreements',len(mismatches),flush=True)
    assert not raw
    return dict(backend='numpy',groups=per_group,changed=mismatches)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('log',type=Path)
    p.add_argument('cifar100',type=Path)
    p.add_argument('--docs',type=Path,default=Path('docs/mosaic4'))
    p.add_argument('--outputs',type=Path,default=Path('docs/mosaic4'))
    args = p.parse_args()
    result = rerun(args.log,args.docs,args.outputs,args.cifar100)
    (args.outputs/'graph_deep_replay.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')


"""Full train-only z90 prediction check on the original device, from NM4."""
import json
from pathlib import Path
from zipfile import ZipFile
from hashlib import sha256

import torch
import codec
import graph
import graph_fold
import search


def decode(z,row):
    parts = []
    for key in ('shared','task_sha'):
        raw = z.read(row[key]+'.nm4')
        assert sha256(raw).hexdigest()==row[key]
        parts.append(codec.unpack(raw))
    shared,task = parts
    assert task.pop('library').hex()==row['shared']
    assert shared['kind']=='dag1'
    assert shared['input']==dict(shape=(3,32,32),dtype='uint8',center=127.5,scale=127.5)
    return shared,task


@torch.no_grad()
def run(bank,manifest,take,config):
    plan = graph_fold.read_plan(manifest)
    ledger = Path('graph_deep_maps.jsonl')
    rows = list(map(json.loads,ledger.read_text().splitlines()))
    assert len(rows)==len({r['checkpoint'] for r in rows})==1200
    selected = set(config.get('only',[]))
    scores = []
    groups = {}
    changed = []
    archive = Path('graph_deep_models.zip')
    with ZipFile(archive) as z:
        for row in rows:
            if selected and row['checkpoint'] not in selected:
                continue
            name = row['task']
            t = manifest[name]
            q = plan['tasks'][name]['query']
            if name not in groups:
                groups[name] = take(bank,t,q)
            x,y = groups[name]
            shared,task = decode(z,row)
            assert task['classes']==t['classes']
            ref = json.loads(Path(row['checkpoint']).with_suffix('.json').read_text())
            assert ref['task']==name and ref['query_sha']==graph_fold.hash_rows(q)
            assert len(ref['pred'])==len(q)*240==len(y)
            assert graph_fold.table_sha(shared['w'])==ref['table_sha']
            f = search.features(shared['lib'],shared['w'].to(x.device),[task['map']],x)[0]
            pred = graph.predict(f,task['head'].to(x.device)).argmax(1).tolist()
            diffs = [j for j,(a,b) in enumerate(zip(ref['pred'],pred)) if a!=b]
            if diffs:
                changed.append(dict(checkpoint=row['checkpoint'],indices=diffs))
            scores.append((row['checkpoint'],sha256(bytes(pred)).hexdigest()))
    assert len(scores)==(len(selected) or 1200)
    return dict(maps=len(scores),predictions=len(scores)*1200,
                disagreements=sum(len(r['indices']) for r in changed),changed=changed,
                ledger=sha256(ledger.read_bytes()).hexdigest(),archive=sha256(archive.read_bytes()).hexdigest(),
                prediction_sha=sha256(json.dumps(scores,separators=(',',':')).encode()).hexdigest())


"""Compare NM4 ledger, archive and the exact RTX replay to independent z90 logs."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from graph_records import records


def reference(log,docs):
    raw = {r['checkpoint']:r for r in records(log)
           if r['method']!='deep_source'}
    assert len(raw)==1200
    for item in json.loads((docs/'graph_deep_replay.json').read_text())['changed']:
        row = raw[item['checkpoint']]
        assert row['task']==item['task']
        assert row['pred'][item['index']]==item['gpu']!=item['cpu']
    ledger = docs/'graph_deep_maps.jsonl'
    archive = docs/'graph_deep_models.zip'
    scores = []
    for row in map(json.loads,ledger.read_text().splitlines()):
        name = row['checkpoint']
        pred = raw.pop(name)['pred']
        assert len(pred)==1200 and set(pred)<=set(range(5))
        scores.append((name,sha256(bytes(pred)).hexdigest()))
    assert not raw
    return dict(maps=len(scores),predictions=1200*len(scores),
                ledger=sha256(ledger.read_bytes()).hexdigest(),
                archive=sha256(archive.read_bytes()).hexdigest(),
                prediction_sha=sha256(json.dumps(scores,separators=(',',':')).encode()).hexdigest())


def verify(log,docs,gpu):
    baseline = reference(log,docs)
    actual = json.loads(gpu.read_text())
    assert actual['disagreements']==0 and not actual['changed']
    for k,v in baseline.items():
        assert actual[k]==v,(k,v,actual[k])
    return baseline


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('log',type=Path)
    p.add_argument('gpu',type=Path)
    p.add_argument('--docs',type=Path,default=Path('docs/mosaic4'))
    args = p.parse_args()
    print(json.dumps(verify(args.log,args.docs,args.gpu),indent=2))

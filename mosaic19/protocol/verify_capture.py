"""Verify all teacher capture entries against on-host file registry."""
from pathlib import Path
import json
import math
import sys
from .verify_selection import require


def verify(root):
    rows = json.loads((root/'teacher_all.json').read_bytes())
    registry = {r['path']:r for r in map(json.loads,(root/'registry.jsonl').read_bytes().splitlines())}
    splits = dict(train=8,calibration=4,dev=4)
    expected = {(layer,s) for layer in range(40) for s in splits}
    require(len(rows)==120 and {(r['layer'],r['split']) for r in rows}==expected,'capture grid')
    require(len(set(r['sha256'] for r in rows))==120,'duplicate capture')
    coverage = {}
    for r in rows:
        s = r['split']
        layer = r['layer']
        name = f'data/L{layer:02}_{s}.pt'
        require(all(registry[name][k]==r[k] for k in ('sha256','bytes')),name)
        require(r['docs']==splits[s] and r['tokens']==256*splits[s],name)
        require(len(r['counts'])==256 and sum(r['counts'])==r['tokens']*8,name)
        require(r['identity_max_abs']==0 and math.isfinite(r['rms']) and r['rms']>0,name)
        coverage[layer,s] = r['counts']
    unseen = [sum(x for x,y in zip(coverage[i,'dev'],coverage[i,'train']) if y==0) for i in range(40)]
    replay = json.loads((root/'ops_replay40.json').read_bytes())
    sequences = json.loads(Path(__file__).with_name('ops_sequences.json').read_bytes())
    digests = {r['doc']:r['token_sha_i32'] for r in sequences}
    require(replay['depth']==40 and sorted(d['doc'] for d in replay['docs'])==[300000,350000],'probe')
    pilot = json.loads((root/'network_pilot.json').read_bytes())
    first, = [r for r in pilot['rows'] if r['id']==300000]
    for d in replay['docs']:
        require(d['token_sha_i32']==digests[d['doc']],'digest')
        require(d['equal'] and d['max_abs']==[0.]*40,'layer output')
        require(d['metrics']['stream']==d['metrics']['teacher'],'head')
        if d['doc']==300000:
            require(d['metrics']['teacher']==first['metrics']['teacher'],'pilot mismatch')
    return dict(replay_equal_layers=80,replay_docs=[300000,350000],files=len(rows),bytes=sum(r['bytes'] for r in rows),
                layer_token_pairs=sum(r['tokens'] for r in rows),
                routed_visits=sum(sum(r['counts']) for r in rows),
                dev_visits=sum(sum(coverage[i,'dev']) for i in range(40)),
                unseen_dev_visits=sum(unseen),unseen_by_layer=unseen)


if __name__=='__main__':
    print(json.dumps(verify(Path(sys.argv[1])),indent=2))

"""Exact empirical document bootstrap for four-document, multi-layer pilot."""
import argparse
import itertools
import json
import math
import statistics
from pathlib import Path


def collect(root,layer):
    prefix = f'L{layer:02}'
    controls = (root/f'controls_{prefix}_allocate_pilot_dev.jsonl').read_text(encoding='utf8')
    rows = {r['method']:r for r in map(json.loads,controls.splitlines())}
    teacher = rows['dp6']
    docs = sorted(teacher['docs'])
    assert len(docs)==4 and teacher['split']=='dev' and teacher['layer']==layer
    for k,q in [(176,131),(192,80)]:
        path = root/f'bank_{prefix}_K{k}_S2_R0_all_q4x{q}.json'
        bank = json.loads(path.read_text(encoding='utf8'))
        dev = bank['inputs']['dev']
        assert bank['inputs']['calibration']['sha256']==teacher['calibration_sha256']
        assert dev['sha256']==teacher['sha256'] and dev['tokens']==teacher['n']
        assert sorted(dev['docs'])==docs
        for variant in ('trained','trained_no_sharing'):
            key = f'K{k}' + ('' if variant=='trained' else '_off')
            out = bank[variant]
            rows[key] = dict(docs={doc:out['docs'][str(i)] for i,doc in enumerate(dev['docs'])},
                             bytes=sum(bank['payload'].values()),moe_nmse=out['moe_nmse'],
                             sha256=dev['sha256'],bank_sha256=bank['sha256'])
    for row in rows.values():
        assert row['sha256']==teacher['sha256'] and sorted(row['docs'])==docs
        for doc in docs:
            for pos in (1,3):
                assert math.isclose(row['docs'][doc][pos],teacher['docs'][doc][pos],rel_tol=1e-5)
    return rows


def analyze(root,layers):
    assert len(set(layers))==len(layers)
    raw = {layer:collect(root,layer) for layer in layers}
    first = raw[layers[0]]
    docs = sorted(first['dp6']['docs'])
    for rows in raw.values():
        assert sorted(rows['dp6']['docs'])==docs and rows.keys()==first.keys()
    def score(method,draw):
        def nmse(layer):
            data = raw[layer][method]['docs']
            return sum(data[d][2] for d in draw)/sum(data[d][3] for d in draw)
        return statistics.geometric_mean(nmse(layer) for layer in layers)
    draws = list(itertools.product(docs,repeat=4))
    boot = {method:[score(method,x) for x in draws] for method in first}
    means = {method:score(method,docs) for method in first}
    pairs = [('K176','K192')]
    for bank in ('K176','K192'):
        pairs.extend((bank,b) for b in (bank+'_off','dp4','dp6','energy_0_138_118'))
    comparisons = []
    for a,b in pairs:
        delta = sorted(x-y for x,y in zip(boot[a],boot[b]))
        comparisons.append(dict(a=a,b=b,delta=means[a]-means[b],low=delta[6],high=delta[249]))
    detail = {layer:{name:{k:v for k,v in row.items() if k in
              ('moe_nmse','bytes','sha256','bank_sha256')} for name,row in rows.items()}
              for layer,rows in raw.items()}
    return dict(layers=layers,docs=docs,draws=len(draws),means=means,comparisons=comparisons,detail=detail)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('directory',type=Path)
    parser.add_argument('--layers',nargs='+',type=int,default=[0,3,20,37])
    args = parser.parse_args()
    print(json.dumps(analyze(args.directory,args.layers),allow_nan=False,indent=2))

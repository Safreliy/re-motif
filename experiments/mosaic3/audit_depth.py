"""Cross-check all CPU L3 label vectors and adjusted intervals using SciPy."""
import argparse
import gzip
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.stats import t

if __package__:
    from . import data
else:
    import data


def run(root,images):
    doc = json.loads((root/'summary.json').read_bytes())
    docs = Path(__file__).resolve().parents[2]/'docs'/'mosaic3'
    manifest = json.loads((docs/'splits-v2.json').read_bytes())
    queries = [data.load(images,'cifar',task,'test') for task in range(16,20)]
    cubes = {}
    count = 0
    for level,mixed in itertools.product(range(1,4),range(2)):
        name = f'L{level}'+('-mixed' if mixed else '')
        cubes[name] = np.empty((4,5,3))
        for seed in range(200,205):
            archive = root/f'cpu-{level}-{mixed}-{seed}.json.gz'
            row = json.loads(gzip.decompress(archive.read_bytes()))
            assert row['freeze'].startswith('ec5a3f0')
            assert (level,mixed,seed)==(row['level'],row['mixed'],row['seed'])
            assert row['source']['train_hash']==[manifest[f'cifar/{i}']['train'] for i in range(12)]
            assert len(row['transfer'])==3
            for rep,block in enumerate(row['transfer']):
                for i,(_,y,ids) in enumerate(queries):
                    assert block['query_hash'][i]==data.idhash(ids)
                    assert block['train_hash'][i]==manifest[f'cifar/{i+16}']['support'][f'20/{rep}']
                    pred = np.asarray(block['model']['pred'][i])
                    assert pred.shape==y.shape and pred.min()>=0 and pred.max()<5
                    cm = np.zeros((5,5),int)
                    np.add.at(cm,(y,pred),1)
                    assert np.array_equal(cm,block['model']['cm'][i])
                    cubes[name][i,seed-200,rep] = np.mean(pred==y)*100
                    count += len(pred)
        assert np.isclose(cubes[name].mean(),doc['results'][name]['acc'])
    assert len(doc['contrasts'])==7
    results = {}
    for k,v in doc['contrasts'].items():
        a,b = k.split(' vs ')
        d = cubes[a]-cubes[b]
        variance = sum(d.mean(tuple(j for j in range(3) if i!=j)).var(ddof=1)/n
                       for i,n in enumerate(d.shape))
        lim = np.sqrt(variance)*t.ppf(1-.025/7,2)
        assert np.allclose([d.mean()-lim,d.mean()+lim],[v['lo_adj'],v['hi_adj']],atol=1e-9,rtol=0)
        results[k] = dict(mean=float(d.mean()),lower=float(d.mean()-lim),upper=float(d.mean()+lim))
    return dict(checked=count,intervals=results)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('depth_confirm',type=Path)
    p.add_argument('images',type=Path)
    args = p.parse_args()
    print(json.dumps(run(args.depth_confirm,args.images),sort_keys=True,indent=2))

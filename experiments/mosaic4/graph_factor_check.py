"""Optional byte-level cross-check from unpacked GPU archives."""
from pathlib import Path
import argparse
import graph_factor
import graph_lineage
import library
import graph
import torch


def verify(logs,root):
    rows = list(graph_lineage.read(logs/'z30.jsonl'))
    frozen = {}
    for stem in ('f01','h01'):
        for r in graph_lineage.read(logs/f'{stem}.jsonl'):
            frozen[r['config']['mode'],r['seed'],r['config']['grow']] = (
                graph_lineage.load_checkpoint(root,r),r['log'][1]['proposals'])
    early = {}
    for r in rows:
        m,s = r['mode'],r['seed']
        model = graph_lineage.load_checkpoint(root,r)
        l,w = model['lib'],model['w']
        graph.validate(l,w)
        meta = r['log']['source']
        case = r['case']
        if case in ('top4','random4'):
            source,proposals = frozen[m,s,True]
            ids = meta['top' if case=='top4' else 'random']
            assert l==source['lib'][:68]+[proposals[i]['type'] for i in ids]
            assert torch.equal(w,early.setdefault((m,s),w))
            assert graph_factor.table_sha(w)==meta['pre_sha']
        else:
            left,right = case.split('_')
            assert l==frozen[m,s,left=='grow'][0]['lib']
            assert torch.equal(w,frozen[m,s,right=='grow'][0]['w'])
        g = library.make_map(l,r['log']['adapt_seed']*1009+r['log']['winner'],m)
        assert model['map']==g
        graph.expand(l,g)
    assert len(rows)==360 and len(early)==10
    print(len(rows),'hard maps and weights verified')


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('logs',type=Path)
    p.add_argument('root',type=Path)
    args = p.parse_args()
    verify(args.logs,args.root)

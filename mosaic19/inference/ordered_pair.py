"""Separate bank reduction order from dense bit width on matched inputs."""
import json
from pathlib import Path
import sys
from .network_audit import latest, resolve
from ..protocol.bootstrap import paired


def compare(roots, tags):
    ref = json.loads(resolve(roots,'network_full176.json').read_bytes())
    prior = None
    for tag in tags:
        events = latest(resolve(roots,'infer_'+tag+'.jsonl'))
        args = events[0]['args']
        assert args['dense'] == (3 if tag=='ordered176d3' else 4)
        assert args.get('ordered_bank',False) == tag.startswith('ordered')
        assert bool(args.get('compact_ple')) == tag.startswith('ordered176compact')
        assert args['ple']==1 and args['hot']==tag.endswith('hot')
        assert args['docs']==17 and args['prose'] and args['sql']
        assert args['sliced_attn'] and args['chunk']==256 and args['group']==4 and not args['cap']
        assert {r['path'].replace(chr(92),'/'):r['sha256'] for r in events if r['event']=='bank'} == ref['sha256']
        docs = {r['id']:r for r in events if r['event']=='dev'}
        sql, = [r['rows'] for r in events if r['event']=='sql']
        assert len(docs)==21 and len(sql)==24
        for corpus,source in [('pilot',ref),('prose',ref['prose'])]:
            rows = []
            for d in source['rows']:
                y = docs[d['id']]
                assert y['token_sha256']==d['token_sha256'] and y['targets']==255
                if prior:
                    x = prior[d['id']]
                    rows.append(dict(id=d['id'],domain=d['domain'],targets=255,nll_t=x['nll'],
                                     nll_s=y['nll'],correct_t=x['correct'],correct_s=y['correct']))
            if prior:
                result = paired(rows)
                print(prev,tag,corpus,result['point'],result['ci95']['growth_pct'])
        for x,y in zip(ref['sql']['teacher']['rows'],sql):
            assert all(x[k]==y[k] for k in ('id','token_sha256','db_sha256','gold'))
        print(tag,'SQL',sum(r['correct'] for r in sql))
        prior,prev = docs,tag


if __name__=='__main__':
    roots = tuple(map(Path,sys.argv[1:]))
    compare(roots,['chosenple1','ordered176quality','ordered176d3'])
    compact = ['ordered176quality','ordered176compact']
    if any((r/'infer_ordered176compacthot.jsonl').exists() for r in roots):
        compact.append('ordered176compacthot')
    compare(roots,compact)

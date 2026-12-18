"""Separate the PLE storage change from the joint dense/runtime change."""
import csv
import json
from pathlib import Path
import sys
from .network_audit import latest,resolve
from ..protocol.bootstrap import paired


def rows(roots):
    ref = json.loads(resolve(roots,'network_full176.json').read_bytes())
    args = []
    measured = {}
    for bit in (0,1):
        tag = f'chosenple{bit}'
        events = latest(resolve(roots,f'infer_{tag}.jsonl'))
        a = events[0]['args'].copy()
        assert a.pop('ple')==bit and a.pop('tag')==tag
        assert a['dense']==4 and a['cap']==0 and not a.get('ordered_bank',False)
        assert not a.get('compact_ple',False)
        a.update(ordered_bank=False,compact_ple=False)
        args.append(a)
        hashes = {e['path'].replace(chr(92),'/'):e['sha256'] for e in events if e['event']=='bank'}
        assert len(hashes)==40 and hashes==ref['sha256']
        assert len({e['pid'] for e in events})==1
        measured[tag] = {e['id']:e for e in events if e['event']=='dev'}
        assert len(measured[tag])==21
    assert args[0]==args[1]
    for corpus,src in [('pilot',ref),('prose',ref['prose'])]:
        for base,alt in [('bank40','chosenple0'),('chosenple0','chosenple1'),('bank40','chosenple1')]:
            pairs = []
            for doc in src['rows']:
                d = doc['id']
                x = doc['metrics']['bank40'] if base=='bank40' else measured[base][d]
                y = measured[alt][d]
                assert doc['token_sha256']==y['token_sha256']==measured['chosenple0'][d]['token_sha256']
                assert x['targets']==y['targets']==doc['metrics']['bank40']['targets']
                pairs.append(dict(id=d,domain=doc['domain'],targets=x['targets'],nll_t=x['nll'],
                                  nll_s=y['nll'],correct_t=x['correct'],correct_s=y['correct']))
            result = paired(pairs)
            lo,hi = result['ci95']['growth_pct']
            yield dict(corpus=corpus,base=base,alt=alt,**result['point'],lo=lo,hi=hi,
                       worse=sum(r['nll_s']>r['nll_t'] for r in pairs),docs=len(pairs))


if __name__=='__main__':
    data=list(rows(tuple(map(Path,sys.argv[1:]))))
    writer=csv.DictWriter(sys.stdout,data[0],lineterminator='\n')
    writer.writeheader()
    writer.writerows(data)

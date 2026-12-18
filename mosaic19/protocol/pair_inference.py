"""Pair inference.run dev logs with model19.network teacher totals by corpus, ID and token digest."""
import argparse
import json
import math
from pathlib import Path
from .bootstrap import paired


def require(condition, label):
    if not condition:
        raise ValueError(label)


def compare(network, events):
    starts = [e for e in events if e['event']=='start']
    require(len(starts)==1 and starts[0]['args']['depth']==40, 'need one complete-depth invocation')
    out = {}
    corpora = ['pilot','prose'] if starts[0]['args'].get('prose') else ['pilot']
    for name in corpora:
        teacher = network if name=='pilot' else network[name]
        subset = [e for e in events if e.get('corpus')==name]
        rows = [e for e in subset if e['event']=='dev']
        totals = [e for e in subset if e['event']=='total']
        require(len(totals)==1 and len(rows)==len(teacher['rows'])>0, 'incomplete or repeated run')
        total = totals[0]
        lookup = {r['id']:r for r in rows}
        require(len(lookup)==len(rows), 'duplicate ID')
        pairs = []
        for ref in teacher['rows']:
            row = lookup.pop(ref['id'])
            t = ref['metrics']['teacher']
            require(row['targets']==t['targets'], 'target count')
            require(len(row['token_sha256'])==64 and row['token_sha256']==ref['token_sha256'], 'token SHA')
            pairs.append(dict(id=row['id'],domain=ref['domain'],targets=row['targets'],
                              nll_t=t['nll'],nll_s=row['nll'],correct_t=t['correct'],correct_s=row['correct']))
        stats = paired(pairs)
        require(stats['targets']==total['targets']==teacher['summary']['teacher']['targets'], 'total targets')
        require(math.isclose(total['nll'],math.fsum(r['nll_s'] for r in pairs)), 'student total NLL')
        require(math.isclose(total['ppl'],stats['point']['ppl_s']), 'student PPL')
        require(math.isclose(teacher['summary']['teacher']['ppl'],stats['point']['ppl_t']), 'reference PPL')
        for key,summary in [('correct_t',teacher['summary']['teacher']),('correct_s',total)]:
            require(math.isclose(summary['accuracy'],sum(r[key] for r in pairs)/stats['targets']),key)
        out[name] = stats
    return out


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('network',type=Path)
    parser.add_argument('inference',type=Path)
    args = parser.parse_args()
    events = [json.loads(line) for line in args.inference.read_bytes().splitlines() if line.strip()]
    print(json.dumps(compare(json.loads(args.network.read_bytes()),events),indent=2,allow_nan=False))

"""Audit real A top-1 changes against saved base scores in the same precision."""
import argparse
import json
from pathlib import Path


def rows(path):
    with path.open(encoding='utf8') as f:
        return {d['id']:d for d in map(json.loads,f)}


def compare(root,stem):
    summary = json.loads((root/f'{stem}.json').read_text())
    base = rows(root/f'{stem}_base.jsonl')
    result = {}
    for name,d in summary.items():
        if name=='base':
            continue
        ranks = rows(root/f'{stem}_{name}.jsonl')
        assert ranks.keys()==base.keys()
        flips = []
        for qid,ref in base.items():
            x = ranks[qid]
            a,b = ref['ranked'][0],x['ranked'][0]
            if a!=b:
                flips.append(dict(id=qid,before=a,after=b,
                    base_gap=ref['scores'][0]-ref['scores'][ref['ranked'].index(b)],
                    split_gap=x['scores'][0]-x['scores'][x['ranked'].index(a)]))
        assert len(flips)==d['changed_chunk_top1']
        delta = {k:d['metrics'][k]-summary['base'][k] for k in ('ndcg10','recall50')}
        result[name]=dict(n=len(ranks),changes=flips,delta=delta,score_max=d['max_delta'],
                          embedding_max=d['embedding_max'])
    return result


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    args = p.parse_args()
    output = {dt:compare(args.root,'fiqa_torch.'+dt) for dt in ('float32','float16')}
    print(json.dumps(output,indent=2))

"""Family-deletion sensitivity on the separate English PG robustness sample."""
import argparse
from pathlib import Path
from hashlib import sha256
import json

import numpy as np

from .check_switch import contrast,english_interaction
from .paired import METRICS,rank_file
from .switch import SEEDS


def leave_one_out(path,first,second,domain='pg',language='en',seeds=SEEDS):
    """Compare seed means within qid, then omit one whole family at a time."""
    def rows(template,seed):
        r = rank_file(path/f'{template.format(seed=seed)}.{domain}.jsonl')
        return {i:v for i,v in r.items() if v['lang']==language}
    pairs = [(rows(first,s),rows(second,s)) for s in seeds]
    ref = pairs[0][0]
    ids = sorted(ref)
    groups = [ref[i]['family'] for i in ids]
    if not all(set(r)==set(ids) and [r[i]['family'] for i in ids]==groups for pair in pairs for r in pair):
        raise ValueError('inconsistent family or query')
    if len(set(groups))<2:
        raise ValueError('insufficient families')
    output = {}
    for metric in METRICS:
        delta = np.asarray([[a[i][metric]-b[i][metric] for i in ids] for a,b in pairs])
        avg = delta.mean(0)
        exclusions = {g:avg[np.array(groups)!=g].mean() for g in sorted(set(groups))}
        nonzero = [i for i,d in zip(ids,avg) if abs(d)>1e-12]
        output[metric] = dict(mean=avg.mean(),means=delta.mean(1).tolist(),
            changed_ids=nonzero,n_changed=len(nonzero),
            n_any_seed=int((np.abs(delta)>1e-12).any(0).sum()),
            affected_families=len({ref[i]['family'] for i in nonzero}),
            minimum=min(exclusions.values()),maximum=max(exclusions.values()),
            omitting_family=exclusions)
    return output


def verify_challenge(path,questions,plan):
    """Verify file identities and recompute metrics from the nominated positive pages."""
    summary = json.loads((path/'summary.json').read_text(encoding='utf8'))
    manifest = summary['manifest']
    if sha256(questions.read_bytes()).hexdigest()!=manifest['question_sha256']:
        raise ValueError('different questions')
    if manifest['bank_sha256']!=plan['bank']:
        raise ValueError('different bank')
    if manifest['maps']!={f'{role}_{s}':dict(file=f'{src}_{s}.u16',
            sha256=plan['map_sha256'][f'{src}_{s}.u16'])
            for role,src in [('own','pg_0'),('foreign','fiqa_0'),('mixed','mixed')] for s in SEEDS}:
        raise ValueError('different maps')
    q = rank_file(questions)
    for label in ['base','fixed','return',*manifest['maps']]:
        file = path/f'{label}.pg.jsonl'
        if sha256(file.read_bytes()).hexdigest()!=summary['metrics'][label]['pg']['rank_sha256']:
            raise ValueError('rank hash changed')
        rows = rank_file(file)
        if set(rows)!=set(q):
            raise ValueError('different sample')
        for i,r in rows.items():
            pos = set(q[i]['pos'])
            ranked = r['ranked']
            if (not pos or len(set(ranked))!=len(ranked) or len(ranked)<50
                    or r['family']!=q[i]['family'] or r['lang']!=q[i]['lang']):
                raise ValueError('invalid rank rows')
            discount = 1/np.log2(np.arange(2,12))
            ndcg = sum(d for d,p in zip(discount,ranked) if p in pos)/sum(discount[:len(pos)])
            recall = len(pos.intersection(ranked[:50]))/len(pos)
            np.testing.assert_allclose([r['ndcg10'],r['recall50']],[ndcg,recall],atol=1e-7,rtol=0.)
    if (path/'fixed.pg.jsonl').read_bytes()!=(path/'return.pg.jsonl').read_bytes():
        raise ValueError('return failed')


def audit(path):
    result = {}
    for first,second in [('own_{seed}','foreign_{seed}'),('own_{seed}','base'),
                         ('foreign_{seed}','base'),('own_{seed}','mixed_{seed}'),('own_{seed}','fixed')]:
        label = first+' vs '+second
        paired = contrast(path,'pg',first,second,language='en')
        deleted = leave_one_out(path,first,second)
        for metric in METRICS:
            if not np.isclose(paired[metric]['delta'],deleted[metric]['mean']):
                raise ValueError('inconsistent delta')
        result[label] = dict(paired=paired,omit=deleted)
    return result


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    parser.add_argument('--questions',type=Path)
    parser.add_argument('--fiqa-dev-ranks',type=Path)
    args = parser.parse_args()
    if args.questions:
        plan = json.loads(Path(__file__).with_name('challenge_plan.json').read_text(encoding='utf8'))
        verify_challenge(args.folder,args.questions,plan)
    result = audit(args.folder)
    if args.fiqa_dev_ranks:
        result['posthoc_interaction_with_fiqa_dev'] = english_interaction(
            args.fiqa_dev_ranks,'0',pg_challenge=args.folder)
    print(json.dumps(result,indent=2))

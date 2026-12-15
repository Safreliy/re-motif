"""Post hoc influence of withholding one PG cluster at a time on the fixed D decision."""
import numpy as np

from .paired import rows, unique, replay


def clusters(data, root):
    questions = unique(rows(data/'pg/test.labeled.jsonl'))
    groups = np.asarray([questions[k]['family'] for k in sorted(questions)])
    def scores(tag):
        return replay(questions, unique(rows(root/(tag+'.pg.test.ranks.jsonl'))))
    base = scores('fp16')
    change = np.mean([scores('adaptivekd-43.75.s'+str(s)) for s in (17,18,19)],axis=0)-base
    output = {}
    for i,name in enumerate(('ndcg10','recall50')):
        delta = change[:,i]
        cases = {str(g):dict(size=int(sum(groups==g)), within=float(delta[groups==g].mean()),
                            without=float(delta[groups!=g].mean())) for g in sorted(set(groups))}
        vals = [r['without'] for r in cases.values()]
        output[name] = dict(full=float(delta.mean()), cases=cases, worst=min(vals), best=max(vals),
                            below=[g for g,item in cases.items() if item['without']<-.01],
                            equal_weight=float(np.mean([e['within'] for e in cases.values()])))
    return output

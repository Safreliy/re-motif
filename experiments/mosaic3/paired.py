"""Supplementary paired diagnostics. Uses fixed test queries, no retraining."""
import itertools
import numpy as np
if __package__:
    from . import stats
else:
    import stats


def small_sample(d):
    """Leave-one-task-out means and a descriptive task sign-flip comparison.

    This symmetry check requires stronger assumptions than just a mean null.
    With four independent task signs even a unanimous result gives p>=0.125.
    """
    v = np.asarray(d).mean(axis=(1,2))
    if not 2<=len(v)<=12:
        return None
    z = np.asarray(list(itertools.product((-1,1),repeat=len(v)))) @ v
    return dict(leave_one_out=((v.sum()-v)/(len(v)-1)).tolist(),
                sign_flip_p=float((np.abs(z)>=abs(v.sum())-1e-12).mean()))


def by_class(rows, levels, methods):
    """Means of class recalls per task, not pooled over unequal classes."""
    table = []
    for t in levels['task']:
        subset = [r for r in rows if r['task']==t]
        scores = {}
        counts = set()
        for m in methods:
            cms = np.array([r['cm'] for r in subset if r['method']==m])
            n = cms.sum(2)
            counts.update(tuple(x.tolist()) for x in n)
            if len(counts)!=1 or np.any(n<=0):
                raise ValueError('unequal class supports')
            scores[m] = (100*cms.diagonal(axis1=1,axis2=2)/n).mean(0).tolist()
        table.append(dict(task=t,query_counts=list(counts.pop()),recall=scores))
    return table


def audit_factorial(rows):
    levels,x = stats.cube(rows)
    out = stats.compare(rows)
    out['sensitivity'] = {k:small_sample(x @ v) for k,v in stats.CONTRASTS.items()}
    out['classes'] = by_class(rows,levels,stats.METHODS)
    return out


def control(rows, a='hl', b='random_graph'):
    levels,x = stats.cube(rows,(a,b))
    d = x[...,0]-x[...,1]
    return dict(levels=levels,first=a,second=b,difference=stats.interval(d),
                sensitivity=small_sample(d))


def q8(rows):
    levels,orig = stats.cube(rows)
    out = {}
    for j,m in enumerate(stats.METHODS):
        by_key = {}
        for r in rows:
            if r['method']!=m:
                continue
            t = r['config']['tasks'].index(r['task'])
            acc = int(r['stats']['q8_correct'][t])
            agree = int(r['stats']['q8_agree'][t])
            n = r['n']
            if not (0<=acc<=n and 0<=agree<=n and abs(acc-r['correct'])<=n-agree):
                raise ValueError('q8 counts')
            by_key[tuple(r[k] for k in stats.FACTORS)] = [100*acc/n,100*agree/n]
        packed = np.array([by_key[k] for k in itertools.product(*levels.values())])
        scores = packed[:,0].reshape(orig.shape[:-1])
        out[m] = dict(q8=stats.interval(scores),delta=stats.interval(scores-orig[...,j]),
                      agreement=float(packed[:,1].mean()))
    return out

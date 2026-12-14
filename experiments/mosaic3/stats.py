"""Paired inference on balanced crossed task x bank x support samples.

Usage: compare(rows) for one phase, dataset, shot and configuration family.
Intervals in percentage points condition on the observed set of query images.
"""
import itertools
import math
import numpy as np

METHODS = ('ff','fl','hf','hl')
FACTORS = ('task','seed','rep')
CONTRASTS = {
    'hl-ff': (-1,0,0,1),
    'hl-fl': (0,-1,0,1),
    'hl-hf': (0,0,-1,1),
    'interaction': (1,-1,-1,1),
}
EFFECTS = {
    'topology': (-.5,.5,-.5,.5),
    'hierarchy': (-.5,-.5,.5,.5),
    'fl-ff': (-1,1,0,0),
    'hf-ff': (-1,0,1,0),
}


def t_critical(df, alpha):
    """Two-sided critical value. Substitute t=sqrt(df) tan(theta).

    The density in theta is proportional to cos(theta)**(df-1). Use integration
    by parts and bisection to avoid a SciPy dependency in the report builder.
    """
    if not isinstance(df,int) or df<1 or not (0<alpha<1):
        raise ValueError((df,alpha))
    def integral(theta):
        s,c = math.sin(theta),math.cos(theta)
        z = theta if df%2 else s
        for k in range(2 if df%2 else 3,df,2):
            z = (s*c**(k-1)+(k-1)*z)/k
        return z
    a,b = 0.,math.pi/2
    target = (1-alpha)*integral(b)
    for _ in range(60):
        m = (a+b)*.5
        if integral(m)<target:
            a = m
        else:
            b = m
    return math.sqrt(df)*math.tan((a+b)*.5)


def interval(values, family=1):
    """Means along each factor and conservative crossed standard error.

    Singletons are held fixed, which does not estimate their population spread.
    """
    x = np.asarray(values,dtype=float)
    if x.ndim!=3 or x.size==0 or not np.isfinite(x).all():
        raise ValueError('need complete [task,seed,rep]')
    mean = float(x.mean())
    result = dict(mean=mean,lo=None,hi=None,lo_adj=None,hi_adj=None,
                  df=None,se=None,margins={},variance={})
    for i,k in enumerate(FACTORS):
        marginal = x.mean(axis=tuple(j for j in range(3) if j!=i))
        result['margins'][k] = marginal.tolist()
        if len(marginal)>1:
            result['variance'][k] = float(marginal.var(ddof=1)/len(marginal))
    if result['variance']:
        df = min(n-1 for n in x.shape if n>1)
        se = math.sqrt(sum(result['variance'].values()))
        w = t_critical(df,.05)*se
        adjusted = t_critical(df,.05/family)*se
        result.update(df=df,se=se,lo=mean-w,hi=mean+w,lo_adj=mean-adjusted,hi_adj=mean+adjusted)
    return result


def validate_row(r):
    cm = np.asarray(r['cm'])
    n = r['n']
    if not (cm.ndim==2 and cm.shape[0]==cm.shape[1] and cm.dtype.kind in 'iu'
            and cm.min()>=0 and n>0 and cm.sum()==n and cm.trace()==r['correct']
            and abs(cm.trace()/n-r['acc'])<1e-12):
        raise ValueError('inconsistent accuracy or confusion: '+r['id'])
    if 'query' in r and (r['query']['n']!=n or r['query']['labels']!=cm.sum(1).tolist()):
        raise ValueError('wrong query counts: '+r['id'])
    return 100*int(cm.trace())/n


def cube(rows, methods=METHODS):
    rows = [r for r in rows if r['method'] in methods]
    if len({(r['dataset'],r['phase'],r['shot']) for r in rows})!=1:
        raise ValueError('need one nonempty dataset, phase and shot')
    levels = {key:sorted({r[key] for r in rows}) for key in FACTORS}
    by_key = {}
    support,query = {},{}
    for r in rows:
        key = tuple(r[k] for k in FACTORS)+(r['method'],)
        if key in by_key:
            raise ValueError('duplicate cell '+str(key))
        by_key[key] = validate_row(r)
        for mapping,subkey,label in [(support,(r['task'],r['rep']),'support'),
                                    (query,r['task'],'query')]:
            h = r[label]['ids_hash']
            if mapping.setdefault(subkey,h)!=h:
                raise ValueError('unpaired '+label+': '+r['id'])
    keys = itertools.product(*levels.values(),methods)
    shape = tuple(map(len,levels.values()))+(len(methods),)
    try:
        x = np.array([by_key[k] for k in keys]).reshape(shape)
    except KeyError as e:
        raise ValueError('missing paired cell '+str(e)) from e
    return levels,x


def compare(rows):
    levels,x = cube(rows)
    return dict(levels=levels,
                accuracy={m:interval(x[...,i]) for i,m in enumerate(METHODS)},
                contrasts={k:interval(x @ v,len(CONTRASTS)) for k,v in CONTRASTS.items()},
                descriptive={k:interval(x @ v) for k,v in EFFECTS.items()})

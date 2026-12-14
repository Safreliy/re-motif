"""Cross-check and combine raw costs, classified examples and model metadata."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
from .analysis import close, costs, method, panel, primary
from .errors import read_rows, read_predictions
from .resources import mosaic, plain, cnn


def read(path):
    return json.loads(Path(path).read_bytes())


def metric_rows(root, pattern, indices):
    tables=[]
    for i in indices:
        name=pattern.format(i)
        path=root/name
        if not path.is_file():
            raise FileNotFoundError(path)
        tables.append(path)
    return read_rows(tables)


def storage(name, inner, methods, nclasses=5):
    """One classification task and the original source readout as kept by the runner."""
    cfg = dict(width=64,group=4,levels=6,inner=inner,pool=2)
    if inner=='cnn':
        stats=cnn(nclasses)
        stats['source_head']=0
    else:
        stats=(plain if inner in ('plain','deep') else mosaic)(cfg,nclasses)
        stats['source_head']=(64*4+1)*50
    if inner in methods:
        observed=methods[inner]['params']
        if stats['one_task']+stats['source_head']!=observed:
            raise ValueError(f'{name} parameter mismatch')
    return stats


def architectures(latency):
    """Count parameters and operations, recompute medians from every timing sample."""
    result={}
    for arch in ('identity','silu','plain','cnn','deep','untied'):
        d=storage(arch,arch,latency['models'])
        d['measurements']={}
        for batch,rows in latency['timings'].items():
            if arch not in rows:
                continue
            rec=rows[arch]
            samples=rec['samples_ms']
            if len(samples)!=len(rows) or min(samples)<=0 or not np.isfinite(samples).all():
                raise ValueError('invalid block timing samples')
            close(np.median(samples),rec['ms'],'latency')
            close(1000*int(batch)/rec['ms'],rec['images_s'],'throughput')
            d['measurements'][batch]=rec
        result[arch]=d
    return result


def sources(root,rows):
    """Trace one adaptation back to each distinct independently trained bank."""
    seen={}
    for r in rows:
        if r['mode']!='reset' and r['pos']!=1:
            continue
        if not r['parent']:
            if r['inner']!='cnn':
                raise ValueError('missing source')
            continue
        key=r['inner'],r['seed']
        if key in seen:
            if (r['parent'],r['parent_sha'])!=(seen[key]['name'],seen[key]['pt_sha']):
                raise ValueError('multiple starting banks')
        else:
            rec=read(root/(r['parent']+'.json'))
            if (rec['pt_sha']!=r['parent_sha'] or rec['name']!=r['parent'] or
                    rec['seed']!=r['seed'] or rec['config']['inner']!=r['inner']):
                raise ValueError('source mismatch')
            seen[key]=rec
    if not seen:
        return dict(n=0,fit_s=0.,bytes=0.,steps=0,batch=0,peak=0)
    recipes={(r['config']['inner'],r['steps'],r['batch']) for r in seen.values()}
    if len(recipes)!=1:
        raise ValueError('multiple source budgets')
    inner,steps,batch=next(iter(recipes))
    return dict(n=len(seen),inner=inner,steps=steps,batch=batch,
                fit_s=float(np.mean([r['fit_s'] for r in seen.values()])),
                bytes=float(np.mean([r['bytes'] for r in seen.values()])),
                peak=max(r['peak'] for r in seen.values()))


def budget(root,rows,stats):
    src=sources(root,rows)
    stats['source']=src
    for pos,cell in enumerate(stats['position'],start=1):
        cell['amortized_s']=(src['fit_s']+cell['cumulative_s'])/pos
        cell['resume_bytes']=cell['retained_bytes']+(src['bytes'] if rows[0]['mode']=='reset' else 0)
    return stats


def label(r):
    """Labels in protocol/controls.json."""
    m=method(r)
    if r["method"]=="fixed":
        return r["inner"]+"_"+m[1]
    if r['method']=='growth':
        return m
    if r['method']=='frozen':
        return 'frozen_'+m[0]
    if r['method']=='nogrowth':
        return 'nogrowth_'+m
    if r['inner']=='plain':
        return 'plain_'+m[1]
    if r['inner']=='cnn':
        return 'cnn'
    raise ValueError('unrecognized control '+r['method'])


def controls(root,rows,audit,sequences):
    groups=defaultdict(list)
    for r in rows:
        if r['task']!='c10all':
            groups[label(r)].append(r)
    result={}
    for method_id,block in sorted(groups.items()):
        info=audit['methods'][method_id]
        out=costs(block,sequences,False)
        close(out['fit_s'],info['curve'][-1]['seconds'],'control timing')
        close(np.mean([r['accuracy'][-1] for r in block]),info['adapt'],'control accuracy')
        result[method_id]=budget(root,block,out)
    if set(result)!=set(audit['methods']):
        raise ValueError('missing control')
    return result


def first_query_index(path):
    raw=Path(path).read_bytes().replace(b'\r\n',b'\n')
    if hashlib.sha256(raw).hexdigest()!='20346045392ef322f8596d20171270aa29cdd4dee1f817f7f8646c3d87bdb086':
        raise ValueError('wrong official query file')
    tasks=json.loads(raw)
    return {task:(np.concatenate(groups),np.repeat(np.arange(len(groups)),list(map(len,groups))))
            for task,groups in tasks.items()}


def paired(root, rows, predictions, audit, k):
    result={}
    for domain in ('c100','c10all'):
        ext=domain=='c10all'
        d=audit[domain][str(k)]
        block=[r for r in rows if (r['task']=='c10all')==ext]
        values=primary(block,predictions,d,ext)
        if not ext:
            for mid,stats in values['costs'].items():
                budget(root,[r for r in block if method(r)==mid],stats)
        result[domain]=values
    return result


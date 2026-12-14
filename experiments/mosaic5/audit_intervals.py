"""Independent factorial replay in integer units, without the stats engine.

For each draw select literal rows, columns and support indices. No resampled
image is treated as a separate independent unit. The two dataset axes never mix.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from audit_splits import require


def quantile(sorted_values, probability):
    index=probability*(len(sorted_values)-1)
    lo=int(index)
    part=index-lo
    return float(sorted_values[lo]*(1-part)+sorted_values[lo+1]*part)


def explicit(counts, n, family):
    require(counts.ndim==3 and counts.dtype.kind=='i', 'integer cube')
    rng=np.random.Generator(np.random.PCG64(5005))
    indices=[]
    for size in counts.shape:
        indices.append(rng.integers(0,size,size=(50000,size)) if size>1 else
                       np.zeros((50000,1),dtype=np.int32))
    all_counts=[]
    for offset in range(0,50000,1000):
        i,j,k=(ix[offset:offset+1000] for ix in indices)
        block=counts[i[:,:,None,None],j[:,None,:,None],k[:,None,None,:]]
        all_counts.append(block.sum((1,2,3)))
    draws=np.sort(np.concatenate(all_counts))*100./(counts.size*n)
    def interval(alpha):
        return [quantile(draws,alpha/2),quantile(draws,1-alpha/2)]
    return dict(mean=100*int(counts.sum())/(counts.size*n),ci95=interval(.05),
                ci_adjusted=interval(.05/family))


def audit(root, result, domain):
    if domain=='confirm':
        tasks=('c10','c11')
        plans=('q01',)
    elif domain in ('c10','c100'):
        tasks=('c10all',) if domain=='c10' else tuple('c'+str(i) for i in range(12,20))
        plans=tuple('t100m'+str(i) for i in range(5))
    else:
        raise ValueError(domain)
    n=10000 if domain=='c10' else 500
    labels=np.arange(n)//(1000 if domain=='c10' else 100)
    counts={name:np.full((len(tasks),5,3),-1,dtype='i8')
            for name in ('static','frequency','local_static','local_frequency')}
    for plan in plans:
        for file in sorted((root/plan).glob('*.npz')):
            job=json.loads(file.with_suffix('.json').read_bytes())
            if job['task'] not in tasks:
                continue
            arm=counts[job['method']]
            index=(tasks.index(job['task']),job['bank'],job['support'])
            require(arm[index]==-1 and job['k']==100,'duplicate or wrong support')
            with np.load(file) as a:
                scores=a['logits']
                # Stable descending sort selects the first column at a tie.
                pred=np.argsort(-scores,axis=1,kind='stable')[:,0]
                require(np.array_equal(labels,a['y']) and np.array_equal(pred,a['pred']), file)
                arm[index]=np.count_nonzero(pred==labels)
    require(all(np.all(x>=0) for x in counts.values()),'incomplete cube')
    a,b,c,d=(counts[m] for m in ('static','frequency','local_static','local_frequency'))
    estimates={'growth_spatial':b-a,'growth_local':d-c,'space_base':a-c,
               'space_growing':b-d,'interaction':b-a-d+c}
    output={}
    for label,values in estimates.items():
        summary=explicit(values,n,4 if label=='growth_spatial' else 8)
        for k in ('mean','ci95','ci_adjusted'):
            np.testing.assert_allclose(summary[k],result['effects'][label][k],rtol=0,atol=1e-10)
        for axis,title in enumerate(('task','bank','support')):
            key=title+'_pp'
            summary[key]=[float(100*np.take(values,i,axis=axis).mean()/n)
                          for i in range(values.shape[axis])]
            if values.shape[axis]>1:
                omitted=[float(100*np.delete(values,i,axis=axis).mean()/n)
                         for i in range(values.shape[axis])]
                summary['omit_'+key]=[min(omitted),max(omitted)]
        output[label]=summary
    return dict(tasks=tasks,n=n,cube_correct={m:x.tolist() for m,x in counts.items()},effects=output)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('results',type=Path)
    parser.add_argument('--confirm',action='store_true')
    args=parser.parse_args()
    raw=json.loads(args.results.read_bytes())
    output=(audit(args.root,raw,'confirm') if args.confirm else
            {k:audit(args.root,raw[k],k) for k in ('c100','c10')})
    print(json.dumps(output,indent=2,allow_nan=False))

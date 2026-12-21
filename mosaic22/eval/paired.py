"""Independent H1 analysis of chronological, flattened worker receipts.

Public input schema: ordered list of jobs. A job has source (S01, ...), context,
arm, input_sha256, ttft_s, decode_s, output_ids and stop. No selection by outcome.
"""
import json,sys,math
from pathlib import Path
import numpy as np
from prefixes import tokhash,digest

CONTEXTS=(256,2048,8192)
def require(cond,why):
    if not cond:
        raise ValueError(why)

def check(rows,sources,candidate):
    out=[]
    contexts=[]
    for i,source in enumerate(sources):
        sequence=['target',candidate,candidate,'target']
        if i%2:
            sequence=[candidate,'target','target',candidate]
        parts=[]
        for j in range(3):
            c=CONTEXTS[(i+j)%3]
            batch=rows[len(contexts)*4:len(contexts)*4+4]
            require(len(batch)==4,'missing ABBA')
            for job,arm in zip(batch,sequence,strict=True):
                require(job['arm']==arm and job['source']==source['id'] and job['context']==c,'unbalanced schedule')
                require(job['input_sha256']==source['token_sha256'][str(c)],'prompt drift')
                require(len(job['output_ids'])==129 and job['stop']=='fixed','incomplete decode')
                require(all(type(x) is int and 0<=x<248320 for x in job['output_ids']),'token ID')
                require(tokhash(job['output_ids'])==job['output_token_sha256'],'output digest')
                require(job['output_ids']==batch[0]['output_ids'],'greedy mismatch')
                require(all(0<job[k]<math.inf for k in ('decode_s','ttft_s')),'invalid timing')
            sign=1 if i%2==0 else -1
            v=sign*sum(math.log(batch[a]['decode_s']/batch[b]['decode_s']) for a,b in [(0,1),(3,2)])/2
            parts.append(v)
            contexts.append((c,v))
        out.append(sum(parts)/3)
    require(len(rows)==4*len(contexts),'extra receipts')
    return np.array(out),contexts

def bootstrap(values):
    rng=np.random.default_rng(220222)
    idx=rng.integers(len(values),size=(10000,len(values)))
    return np.quantile(values[idx].mean(axis=1),[.025,.975])

def summarize(rows,sources,candidate):
    require(candidate!='target' and 6<=len(sources)<=12,'candidate or n')
    v,contexts=check(rows,sources,candidate)
    report={}
    for c in CONTEXTS:
        q=[np.quantile([r['ttft_s'] for r in rows if r['context']==c and r['arm']==arm],[.50,.95]) for arm in ('target',candidate)]
        report[c]=dict(target=q[0].tolist(),candidate=q[1].tolist(),ratio=(q[1]/q[0]).tolist(),
                       lift=math.expm1(np.mean([x for k,x in contexts if k==c])))
    estimate=math.expm1(v.mean())
    ci=np.expm1(bootstrap(v)).tolist()
    timing=estimate>=.10 and ci[0]>0 and max(max(r['ratio']) for r in report.values())<=1.05
    return dict(n=len(v),lift=estimate,ci95=ci,contexts=report,timing_pass=bool(timing),
                pending='Independent real-EOS parity and candidate identity required before acceptance')

def power(sigma,n):
    # Simulate the registered source-level test with the same bootstrap draws
    # for each trial, batched to avoid a 10000 x 10000 temporary allocation.
    require(0<sigma<math.inf and 6<=n<=12,'invalid pilot SD or size')
    x=np.random.default_rng(220223).normal(math.log1p(.1),sigma,size=(10000,n))
    idx=np.random.default_rng(220222).integers(n,size=(10000,n))
    weights=np.eye(n)[idx].mean(axis=1)
    lower=np.concatenate([np.quantile(batch@weights.T,.025,axis=1) for batch in np.array_split(x,100)])
    return dict(n=n,sd=sigma,detection=float((lower>0).mean()),
                joint_estimate_ci=float(((lower>0)&(x.mean(axis=1)>=math.log1p(.1))).mean()),
                scope='log-normal model; excludes TTFT, parity and operational failures')

if __name__=='__main__':
    data=Path(sys.argv[1]).read_bytes()
    require(digest(data)=='7906c39f8ac331b2d1ab26ef4edeaa61e7272154a09f556b5eec61c97fc4f0d2','source lock')
    print(json.dumps(summarize(json.loads(Path(sys.argv[2]).read_bytes()),json.loads(data)[:int(sys.argv[3])],sys.argv[4]),indent=2))

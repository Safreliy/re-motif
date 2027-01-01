"""Exercise smoke receipt checks including the real codec at full depth, offline."""
import os
import sys
import json
import copy

from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'pilot'))
import run as b
import analyze as a


def must_reject(fn):
    try:
        fn()
    except (KeyError,AssertionError,ValueError):
        return
    raise AssertionError('Invalid receipt accepted')


t = b.torch
t.set_num_threads(2)
t.manual_seed(22)
b.m.layout(256)
pool = t.randint(0,512,(20,129))
data = (b.np.arange(447,dtype='<i4'),pool,pool[:2],[(6,1,128,128,0),(17,1,128,128,0)],{})
job = a.JOBS[0]
assert list(b.JOBS)==a.JOBS
assert a.sha((a.ROOT/'run.py').read_bytes())==a.RUNNER
# Synthetic batch-2 test. Adjust accounting to emulate the queue's batch size
# only in this in-memory fixture. No result files are written.
smoke = dict(started=1,ended=2,setup_s=.1,job=job,seed=32200,source=b.SOURCE,
             runner=a.RUNNER,seconds=0,steps=32,runs=[],data={})
for arm in b.ARMS:
    r = b.train(data,32200,arm,0,32,depth=6,batch=2)
    r['labels'] *= 64
    smoke['runs'].append(r)

def encode(v):
    return json.dumps(v,allow_nan=False).encode()

summary,_ = a.check(encode(smoke),job)
assert len(summary)==5
for key,bad in [('bytes',0),('docs',[]),('order_sha','wrong'),('hard_equal',False)]:
    fixture = copy.deepcopy(smoke)
    fixture['runs'][2][key] = bad
    must_reject(lambda:a.check(encode(fixture),job))
for key,bad in [('mask','0'*768),('forced',1)]:
    fixture = copy.deepcopy(smoke)
    fixture['runs'][2]['events'][4][key] = bad
    must_reject(lambda:a.check(encode(fixture),job))

receipts = {}
for j in a.JOBS[1:]:
    seed,arms,seconds,steps = b.JOBS[j]
    v = copy.deepcopy(smoke['runs'][b.ARMS.index(arms[0])])
    v['train_s'] += 600
    v['total_s'] += 600
    receipts[j] = encode(dict(smoke,job=j,seed=seed,seconds=seconds,steps=steps,runs=[v]))
for n in (3,4):
    res = a.aggregate(receipts,n)
    for k,c in res['comparisons'].items():
        assert a.math.isclose(c['delta_pct'],100*(res['ppl']['live']/res['ppl'][k]-1),abs_tol=1e-10)
        assert c['p_sign']>=.5**n
        assert c['p_holm']>=c['p_sign']
    encode(res)
must_reject(lambda:a.aggregate({},3))
receipts[a.JOBS[1]] = receipts[a.JOBS[2]]
must_reject(lambda:a.aggregate(receipts,3))
print('CPU full-depth checks and synthetic aggregation passed')

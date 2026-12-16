"""Paired A diagnostics from two complete trainer journals (dev only)."""
import argparse
import json
import math
from pathlib import Path
import statistics

if __package__:
    from .a_configs import MODELS
    from .model import Model, Config
else:
    from a_configs import MODELS
    from model import Model, Config


def check(condition, message):
    if not condition:
        raise ValueError(message)


def inspect(path):
    path = Path(path)
    if path.is_dir():
        path /= "metrics.jsonl"
    check(path.name == "metrics.jsonl", "expected training journal")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines()]
    start, end = rows[0], rows[-1]
    check(start['event']=='start' and end['event']=='end', "incomplete run")
    c = start["config"]
    check(not c.get('wall_s'), "requires a fixed token budget")
    mc = Config(**dict(c['model'], seed=c['seed']))
    seq = c.get('seq', mc.seq)
    check(mc.kind in ('hier','flat','two_stage','dense','tied'), "outside branch A")
    model = Model(mc)
    routes = model.graph()['routes']
    check(start['budget']==model.budget(seq), "budget mismatch")
    for row in rows:
        check(row['step']*seq*c['batch']==row['tokens'], "token count")
        if row['event'] in ('start','resume','end'):
            check(row['routes']==routes==row['graph']['routes'], "routes changed")
        if row['event']=='resume':
            check(row['config']==c and row['data_sha256']==start['data_sha256'], "resume mismatch")
    train = [r for r in rows if r['event']=='train']
    dev = [r for r in rows if r['event']=='dev'][-1]
    check(end['step']==dev['step']==train[-1]['step']==c['steps'], "wrong endpoint")
    check(sum(r['n_tokens'] for r in train)==end['tokens'], "missing train interval")
    docs = dev['docs']
    lengths = [(d['id'],d['n_tokens']) for d in docs]
    check(len({i for i,n in lengths})==len(docs), "duplicate dev ID")
    total = math.fsum(d['nll_sum'] for d in docs)
    count = sum(n for _,n in lengths)
    check(count==dev['n_tokens'] and math.isclose(total,dev['nll_sum'],rel_tol=1e-10),
          "dev totals mismatch")
    nll = total/count
    check(math.isclose(math.exp(nll),dev['ppl'],rel_tol=1e-10), "bad dev PPL")
    label = next((name for name, params in MODELS.items() if Config(**dict(params,seed=c['seed']))==mc),None)
    check(label is not None, "unregistered model, expected a base or A preset")
    conditions = {k:v for k,v in c.items() if k not in ('model','save','log_every','eval_every')}
    conditions.update(data_sha256=start['data_sha256'], torch_version=start['torch_version'], seq=seq)
    norms = [r['grad_norm'] for r in train]
    check(all(math.isfinite(n) for n in norms), "non-finite gradient")
    info = dict(name=label,path=str(path),nll=nll,ppl=math.exp(nll),tokens=end['tokens'],
                train_s=end['train_s'],logged_grad_median=statistics.median(norms),
                logged_grad_max=max(norms),logged_grad_count=len(norms),
                gain=end['graph'].get('stage_gain'),budget=start['budget'])
    return conditions, lengths, info


def compare(left,right):
    a,docs,x = inspect(left)
    b,other,y = inspect(right)
    check(a==b, "different conditions: " + str([k for k in a.keys()|b.keys() if a.get(k)!=b.get(k)]))
    check(docs==other, "dev document IDs or lengths differ")
    return dict(conditions=a,dev_documents=len(docs),dev_tokens=sum(n for _,n in docs),
                left=x,right=y,ppl_delta_percent=100*math.expm1(x['nll']-y['nll']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('left', type=Path)
    parser.add_argument('right', type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.left,args.right),indent=2,allow_nan=False))

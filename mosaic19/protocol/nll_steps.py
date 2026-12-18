"""Nats per scored token, successive changes. Not causal attribution."""
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
from .bootstrap import paired
from .pair_inference import compare, require


def stages(base,update,tag):
    def read(name):
        return (update/name if (update/name).exists() else base/name).read_bytes()
    key = {'chosen':'bank40','dp6':'dp6','b7':'b7'}[tag]
    raw = read('network_dp176.json')
    saved = json.loads(Path(__file__).with_name('verified_dp.json').read_bytes())
    require(hashlib.sha256(raw).hexdigest()==saved['network_sha256'],'network SHA')
    net = json.loads(raw)
    views = []
    configs = []
    for bits in [0,1]:
        events = [json.loads(line) for line in read(f'infer_{tag}ple{bits}.jsonl').splitlines()]
        pid, = {e['pid'] for e in events}
        args = events[0]['args'].copy()
        require(args.pop('ple')==bits and args.pop('tag')==tag+'ple'+str(bits),'PLE')
        for opt in ['ordered_bank','compact_ple']:
            require(not args.pop(opt,False),opt)
        require(args['cap']==0 and args['dense']==4 and args['sliced_attn'],'packed mode')
        configs.append(args)
        if tag=='dp6':
            plan, = [e for e in events if e['event']=='dp_plan']
            require(plan['sha256']==net['dp_sha256'],'plan')
        else:
            banks = [e for e in events if e['event']=='bank']
            require([e['layer'] for e in banks]==list(range(40)),'banks')
            for i,e in enumerate(banks):
                path = net['configs'][key][str(i)]
                require(e['path'].replace(chr(92),'/')==path and e['sha256']==net['sha256'][path],'bank')
        compare(net,events)
        views.append({e['id']:e for e in events if e['event']=='dev'})
    require(configs[0]==configs[1],'other switches')
    for corpus,rows in [('technical',net['rows']),('prose',net['prose']['rows'])]:
        values = [[r['metrics']['teacher'],r['metrics'][key],*(v[r['id']] for v in views)] for r in rows]
        for j,stage in enumerate(['teacher',key,'dense4ple0','dense4ple1']):
            pairs = [dict(id=r['id'],domain=r['domain'],targets=v[j]['targets'],
                          nll_t=v[max(0,j-1)]['nll'],nll_s=v[j]['nll']) for r,v in zip(rows,values)]
            stats = paired(pairs)
            lo,hi = stats['ci95']['growth_pct']
            avg = math.fsum(p['nll_s'] for p in pairs)/stats['targets']
            delta = math.fsum(p['nll_s']-p['nll_t'] for p in pairs)/stats['targets']
            yield [tag,corpus,stage,stats['targets'],avg,delta,math.log1p(lo/100),
                   math.log1p(hi/100),math.exp(avg),stats['point']['growth_pct'],lo,hi]


if __name__=='__main__':
    rows = [row for tag in sys.argv[3:] for row in stages(Path(sys.argv[1]),Path(sys.argv[2]),tag)]
    writer = csv.writer(sys.stdout,lineterminator='\n')
    writer.writerow('run corpus stage targets nll delta lo95 hi95 ppl growth_pct lo95_pct hi95_pct'.split())
    writer.writerows(rows)

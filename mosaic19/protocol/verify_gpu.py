"""Check paired dev quality of initial 40-layer q214 and K176 GPU runs."""
import hashlib
import json
from pathlib import Path
import sys
from .bootstrap import paired
from .pair_inference import compare, require
from .pair_sql import paired_sql


def check(base, update):
    def source(name):
        return (update/name if (update/name).exists() else base/name).read_bytes()
    raw = source('network_full176.json')
    expected = json.loads(Path(__file__).with_name('verified_full176.json').read_bytes())
    require(hashlib.sha256(raw).hexdigest()==expected['network_sha256'],'teacher log changed')
    teacher = json.loads(raw)
    tasks = json.loads(source('sql_dev.json'))
    out = {}
    by_run = {}
    sql = {}
    for tag in ('q214','chosenple1'):
        raw = source('infer_'+tag+'.jsonl')
        events = [json.loads(line) for line in raw.splitlines()]
        pid, = {e['pid'] for e in events}
        args = events[0]['args']
        require(args['tag']==tag and args['cpu_layers']==0 and args['dense']==4 and
                args['ple']==1 and not args['hot'] and args['ple_head'] is None and not args['dp']
                and args['cap']==0 and args['bits']==2 and args['upgrade']==0,'configuration')
        require([e['layer'] for e in events if e['event']=='layer']==list(range(40)),'layer order')
        banks = [e for e in events if e['event']=='bank']
        if tag=='chosenple1':
            require([e['layer'] for e in banks]==list(range(40)),'bank order')
            for e in banks:
                path = teacher['configs']['bank40'][str(e['layer'])]
                require(e['path'].replace(chr(92),'/')==path and e['sha256']==teacher['sha256'][path],'bank SHA')
        else:
            require(not banks and args['bank'] is None,'unexpected bank')
        require(sum(e['event']=='dev' for e in events)==21 and sum(e['event']=='bench' for e in events)==9,'incomplete')
        sql[tag], = [e for e in events if e['event']=='sql']
        by_run[tag] = {e['id']:e for e in events if e['event']=='dev'}
        out[tag] = dict(pid=pid,sha256=hashlib.sha256(raw).hexdigest(),bank_hashes=len(banks),
                        vs_teacher=compare(teacher,events),
                        sql=paired_sql(tasks,teacher['sql']['teacher'],sql[tag]))
    direct = dict(sql=paired_sql(tasks,sql['q214'],sql['chosenple1']))
    for name,rows in [('pilot',teacher['rows']),('prose',teacher['prose']['rows'])]:
        pairs = []
        for row in rows:
            i = row['id']
            a,b = by_run['q214'][i],by_run['chosenple1'][i]
            pairs.append(dict(id=i,domain=row['domain'],targets=a['targets'],nll_t=a['nll'],nll_s=b['nll'],
                              correct_t=a['correct'],correct_s=b['correct']))
        direct[name] = paired(pairs)
        direct[name]['wins'] = sum(r['nll_s']<r['nll_t'] for r in pairs)
    out['chosenple1_vs_q214'] = direct
    return out


if __name__=='__main__':
    print(json.dumps(check(Path(sys.argv[1]),Path(sys.argv[2])),indent=2,allow_nan=False))

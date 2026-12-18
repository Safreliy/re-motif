"""Pair packed full-depth runs with teacher, routed-only control and K176 PLE1."""
import hashlib
import json
from pathlib import Path
import sys

from .bootstrap import paired
from .pair_inference import require,compare
from .pair_sql import paired_sql


def check(base,update,tag):
    def read(name):
        return (update/name if (update/name).exists() else base/name).read_bytes()

    def digest(raw):
        return hashlib.sha256(raw).hexdigest()

    def frozen(file):
        return json.loads(Path(__file__).with_name(file).read_bytes())

    netraw = read('network_dp176.json')
    require(digest(netraw)==frozen('verified_dp.json')['network_sha256'],'network changed')
    net = json.loads(netraw)
    sql_manifest = json.loads(read('sql_dev.json'))
    sql = net['sql'].copy()
    rows = {}
    result = {}
    for run in ('chosenple1',tag):
        raw = read(f'infer_{run}.jsonl')
        events = [json.loads(line) for line in raw.splitlines()]
        pid, = {e['pid'] for e in events}
        args = events[0]['args']
        require(args['tag']==run and args['ple']==1 and args['dense']==4 and args['sliced_attn']
                and not args['cpu_layers'] and not args['hot'] and args['ple_head'] is None and
                not args['cap'] and not args.get('ordered_bank'), 'GPU configuration')
        require([e['layer'] for e in events if e['event']=='layer']==list(range(40)),'layer order')
        require(sum(e['event']=='bench' for e in events)==9,'incomplete benchmarks')
        if run=='chosenple1':
            require(digest(raw)==frozen('verified_gpu.json')[run]['sha256'],'K176 log')
        elif run=='mix96':
            energy = read('energy.json')
            record, = [e for e in events if e['event']=='calibration']
            require(digest(energy)==record['energy_sha256'],'energy SHA')
            data = json.loads(energy)
            require(data['split']=='calibration' and data['depth']==40 and
                    sorted(d['id'] for d in data['docs'])==
                    list(range(200000,200017))+list(range(250000,250004)) and
                    all(d['tokens']==256 for d in data['docs']),'calibration IDs')
            require(args['stream'] and not args['bank'] and not args['dp'] and
                    not args.get('compact_ple') and args['bits']==2 and args['upgrade']==96,'mix96')
            for layer in (e for e in events if e['event']=='layer'):
                scores = data['energy'][layer['layer']]
                order = sorted(range(256),key=lambda i:-scores[i])
                require(layer['q3_ids']==order[:96],'q3 IDs')
        elif run=='dp6ple1':
            plan, = [e for e in events if e['event']=='dp_plan']
            require(args['dp'] and not args['bank'] and plan['sha256']==net['dp_sha256'],'DP6 plan')
        elif run=='b7ple1':
            banks = [e for e in events if e['event']=='bank']
            require([e['layer'] for e in banks]==list(range(40)),'B7 layers')
            for b in banks:
                path = net['configs']['b7'][str(b['layer'])]
                require(b['path'].replace(chr(92),'/')==path and b['sha256']==net['sha256'][path],'B7 SHA')
        else:
            raise ValueError(run)
        loaded, = [e for e in events if e['event']=='loaded']
        ple, = [e for e in events if e['event']=='ple']
        require(ple['registered_cuda']==2880064512 and loaded['registered_cpu']==0,'PLE1 storage')
        compare(net,events)
        sql[run], = [e for e in events if e['event']=='sql']
        rows[run] = {e['id']:e for e in events if e['event']=='dev'}
        require(len(rows[run])==21,'dev count')
        result[run] = dict(pid=pid,sha256=digest(raw),sql_correct=sql[run]['correct'],
                           sql_nll=sum(r['nll'] for r in sql[run]['rows'])/24)
        if tag=='mix96':
            result[run]['experts_bytes'] = loaded['experts_bytes']
    references = ['teacher','chosenple1']
    if tag!='mix96':
        references.append(tag.removesuffix('ple1'))
    for reference in references:
        entry = dict(sql=paired_sql(sql_manifest,sql[reference],sql[tag]))
        groups = {'technical':net['rows'],'prose':net['prose']['rows']}
        for r in net['rows']:
            groups.setdefault(r['domain'],[]).append(r)
        for domain,docs in groups.items():
            pairs = []
            for r in docs:
                i = r['id']
                a = rows[reference][i] if reference in rows else r['metrics'][reference]
                b = rows[tag][i]
                pairs.append(dict(id=i,domain=r['domain'],targets=b['targets'],nll_t=a['nll'],
                                  nll_s=b['nll'],correct_t=a['correct'],correct_s=b['correct']))
            entry[domain] = paired(pairs)
            entry[domain]['wins'] = sum(x['nll_s']<x['nll_t'] for x in pairs)
        result['vs_'+reference] = entry
    return result


if __name__=='__main__':
    print(json.dumps(check(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]),indent=2,allow_nan=False))

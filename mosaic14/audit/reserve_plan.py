"""Independent schedule audit for dev-only reserve #3975."""
import json
from hashlib import sha256
from copy import deepcopy
from pathlib import Path

if __package__:
    from .extra import COMBO,combo_selection,RESERVE,reserve_config
    from .paired import read_run
    from .paired import MAIN,require
    from .telemetry import STOP
else:
    from extra import COMBO,combo_selection,RESERVE,reserve_config
    from paired import read_run
    from paired import MAIN,require
    from telemetry import STOP


def order(budget):
    """Each full triple consumes three slots. Leftover slots go to combo first."""
    require(type(budget) is int and budget>=0,'invalid reserve budget')
    slots = min(24, budget//65)
    triples = min(len(MAIN), slots//3)
    ids = []
    for i,s in enumerate(MAIN[:triples]):
        ids.append(f'extra_combo_{s}')
        pair = [f'extra_c_balanced_{s}',f'extra_c_replay_{s}']
        ids.extend(pair[::-1] if i%2 else pair)
    remaining = slots-len(ids)
    if triples<len(MAIN):
        ids.extend(f'extra_combo_{s}' for s in MAIN[triples:triples+remaining])
        remaining = slots-len(ids)
    ids.extend(f'extra_b_aligned_{s}' for s in MAIN[:remaining])
    return ids


def validate(record,grid=False):
    budget = record['budget_s']
    require(record['delay_s']>=0 and budget+record['delay_s']+record['utc_epoch']<=STOP+1,
            'reserve deadline')
    if grid:
        require(budget>=130,'reserve grid budget')
        expected = ['extra_combo_197_0.0015','extra_combo_197_0.003']
    else:
        expected = order(budget)
    require(expected and record['ids']==expected,'reserve order')
    return expected



def aligned_releases(initial, releases, starts):
    sequence = order(24*65)
    issued = validate(initial).copy()
    last = initial['utc_epoch']
    for record in releases:
        ids = record['ids']
        budget = record['budget_s']
        stamp = record['utc_epoch']
        delay = record['delay_s']
        require(last<=stamp<STOP and delay>=0 and budget+delay+stamp<=STOP+1,
                'aligned deadline')
        require(ids and 65*len(ids)<=min(budget,STOP-stamp),'aligned budget')
        require(len(issued)>=18 and ids==sequence[len(issued):len(issued)+len(ids)],
                'aligned sequence')
        issued.extend(ids)
        last = stamp
    actual = [r[2] for r in starts if r[1]=='start' and r[2].startswith('extra_b_aligned_')]
    planned = [key for key in issued if key.startswith('extra_b_aligned_')]
    require(actual==planned[:len(actual)],'aligned starts')
    for record in [initial,*releases]:
        for row in starts:
            if row[1]=='start' and row[2] in record['ids']:
                require(row[0]>=record['utc_epoch'],'start before release')
    return dict(issued=planned,started=actual)


def expected_plan(dev):
    group = {m:{s:dev[f'{m}_{s}'] for s in MAIN} for m in COMBO}
    winner, means = combo_selection(dev,group)
    sources = {}
    for model, rows in group.items():
        entries = [dict(run=f'{model}_{s}',metrics_sha256=r['sha256'],nll=r['nll'])
                   for s,r in rows.items()]
        sources[model] = dict(entries=entries,nll=means[model])
    base = deepcopy(dev[winner+'_197_0.0015']['config'])
    base['model']['stage_norm'] = 'layer'
    base['save'] = False
    grid = {f'extra_combo_197_{lr}':dict(base,lr=lr) for lr in (.0015,.003)}
    configs = {}
    aligned = {}
    for s in MAIN:
        configs[f'extra_combo_{s}'] = dict(base,lr='grid_minimum',seed=s)
        for name in RESERVE:
            cfg = reserve_config(dev,name,s)
            dest = aligned if name=='b_aligned' else configs
            dest[f'extra_{name}_{s}'] = cfg
    sequence = order(18*65)
    groups = [[[k,configs[k]] for k in sequence[i:i+3]] for i in range(0,18,3)]
    return dict(winner=winner,sources=sources,grid=grid,groups=groups,aligned=aligned,
                compare_to=['hier_both','a_layer_norm',winner],
                timing=dict(utc='2026-12-16T14:50:00Z',minimum_per_run_s=65,minimum_triplet_s=195))


def verify_plan(root):
    raw = root.parents[1]/'raw'
    keys = [f'{m}_{s}' for m in (*COMBO,'c_fixed') for s in MAIN]
    keys.extend(f'{m}_197_0.0015' for m in COMBO)
    dev = {}
    for key in keys:
        require((raw/(key+'.rc')).read_text().strip()=='0','failed source '+key)
        dev[key] = read_run(raw/key/'metrics.jsonl')
        require(dev[key]['config']==json.loads((root/'cfg'/(key+'.json')).read_bytes()),
                'reserve source config '+key)
    payload = (root/'reserve.json').read_bytes()
    actual = json.loads(payload)
    expected = expected_plan(dev)
    require(actual.keys()==expected.keys(),'reserve fields')
    for key,value in expected.items():
        require(actual[key]==value,'reserve mismatch '+key)
    return dict(winner=expected['winner'],sha256=sha256(payload).hexdigest())

def check(root):
    results = {}
    require((root/'reserve.json').is_file(),'reserve.json missing')
    results['plan'] = verify_plan(root)
    for phase in ('grid','followup'):
        path = root/f'reserve_{phase}.json'
        if path.exists():
            record = json.loads(path.read_bytes())
            ids = validate(record,phase=='grid')
            results[phase] = dict(budget_s=record['budget_s'],jobs=len(ids))
    if 'followup' in results:
        raw = root.parents[1]/'raw'
        frozen = json.loads((root/'reserve.json').read_bytes())
        cfg = dict(pair for group in frozen['groups'] for pair in group)
        cfg.update(frozen['aligned'])
        chosen = json.loads((root/'selection_extra.json').read_bytes())
        scores = {lr:read_run(raw/f'extra_combo_197_{lr}'/'metrics.jsonl')['nll']
                  for lr in (.0015,.003)}
        lr = min(scores,key=scores.get)
        require(chosen['lr']==lr,'combo selection')
        jobs = json.loads((root/'jobs.json').read_bytes())
        require(list(jobs)[355:355+len(ids)]==ids,'reserve commands')
        events = [json.loads(line) for line in (raw/'events.jsonl').read_bytes().splitlines()]
        started,done = [],[]
        for key in ids:
            expected = cfg[key]
            if expected['lr']=='grid_minimum':
                expected = dict(expected,lr=lr)
            require(json.loads((root/'cfg'/(key+'.json')).read_bytes())==expected,'cfg '+key)
            exe = 'src/c_reserve.py' if key.startswith('extra_c_') else 'src/train.py'
            require(jobs[key]==[exe,'--config','cfg/'+key+'.json','--data','D:/MosaicXIII/data',
                                '--out','raw/'+key],'argv '+key)
        for row in events:
            if row[1] not in ('start','end') or row[2] not in ids:
                continue
            key = row[2]
            if row[1]=='start':
                require(row[0]>=record['utc_epoch'] and row[4]==jobs[key] and started==done,
                        'reserve start '+key)
                started.append(key)
            else:
                require(row[3]==0 and (raw/(key+'.rc')).read_text().strip()=='0','rc '+key)
                done.append(key)
                require(started==done,'reserve end '+key)
        require(started==ids[:len(started)],'reserve order or repeat')
        results['followup'].update(started=len(started),completed=len(done))
    return results


if __name__=='__main__':
    import sys
    print(json.dumps(check(Path(sys.argv[1]))))

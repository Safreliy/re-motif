"""Recompute d256 choices and compare planned commands, configs and event records."""
import argparse
import math
import json
from pathlib import Path
if __package__:
    from .campaign import roster, sha, SOURCE
    from .cohort import best, MAIN, tuned_index
    from .paired import read_run, require, near
else:
    from campaign import roster, sha, SOURCE
    from cohort import best, MAIN, tuned_index
    from paired import read_run, require, near


def expected(selected):
    winner = best(selected)
    require(winner=='c_slow','winner differs from #3942')
    configs = {}
    for key,(label,seed,wall) in roster(winner).items():
        if label.startswith('large_'):
            if seed!=MAIN[0]:
                continue
            src = label.removeprefix('large_')
            base = selected[src]['config']
            model = dict(base['model'],d=384,heads=6,seq=512,hidden=384 if src=='narrow' else 1152)
            for lr in (.0015,.003):
                configs[f'{label}_197_{lr}'] = dict(base,model=model,batch=16,lr=lr,save=False)
            continue
        cfg = dict(selected[label]['config'],seed=seed,save=True)
        if wall:
            cfg.update(wall_s=48,warmup=204)
        configs[key] = cfg
    for seed in MAIN:
        configs[f'extra_wall_c_fixed_{seed}'] = dict(selected['c_fixed']['config'],seed=seed,
                                                   wall_s=48,warmup=204,save=False)
    return configs


def verify_scale_order(names, winner):
    labels = [label for label,seed,_ in roster(winner).values()
              if seed==MAIN[0] and label.startswith('large_')]
    grid = [f'{label}_197_{lr}' for lr,group in ((.0015,labels),(.003,labels[::-1]))
            for label in group]
    offset = 84 + 42 + len(MAIN)  # equal tokens, equal time, paired fixed controls
    end = offset + len(grid)
    require(len(labels)==6 and names[offset:end]==grid, 'scale LR order')
    if len(names)>end:
        runs = [f'{label}_{seed}' for seed,group in zip(MAIN[:2],(labels,labels[::-1]))
                for label in group]
        require(names[end:]==runs, 'scale order')


def verify_order(names):
    for i,seed in enumerate(MAIN):
        slow = names.index(f'wall_c_slow_{seed}')
        fixed = names.index(f'extra_wall_c_fixed_{seed}')
        require(fixed-slow==(-1)**i, f'wall pair {seed}')
    for prefix,count in [('',14),('wall_',7)]:
        def labels(seed):
            suffix = '_'+str(seed)
            return [k.removesuffix(suffix) for k in names if k.endswith(suffix)
                    and (k.startswith(prefix) if prefix else not k.startswith(('wall_','extra_','large_')))
                    and k!='b_probe_101']
        for a,b in zip(MAIN[::2],MAIN[1::2]):
            require(len(labels(a))==count and labels(a)==labels(b)[::-1], f'order {prefix}{a}/{b}')


def verify_job(raw,key,cfg,begin,end):
    require((raw/(key+'.rc')).read_text().strip()=='0','return code '+key)
    path = raw/key/'metrics.jsonl'
    rows = list(map(json.loads,path.read_bytes().splitlines()))
    require(rows[0]['config']==cfg and rows[0]['data_sha256']==SOURCE,'actual config '+key)
    times = [r['utc_epoch'] for r in rows]
    require(begin<=times[0] and times[-1]<=end and all(a<=b for a,b in zip(times,times[1:])),
            'journal outside queue window '+key)
    run = read_run(path)
    require(run['seconds']<=end-begin and len(run['docs'])==60 and
            sum(d['n_tokens'] for d in run['docs'])==321863,'endpoint '+key)
    return run['sha256']


def check_history(path, current, extend=False):
    previous = json.loads(path.read_bytes()) if path.exists() else {}
    for key,digest in previous.items():
        require(current.get(key)==digest, 'missing or changed training log '+key)
    if extend and len(current)>len(previous):
        tmp = path.with_suffix('.json.tmp')
        tmp.write_text(json.dumps(current,indent=2,sort_keys=True)+'\n',encoding='utf-8')
        tmp.replace(path)
    return len(current) if extend else len(previous)


def verify_grid(raw, records):
    tuning = {}
    for label,record in records.items():
        require(record['name']==label and [v['lr'] for v in record['cells']]==[.0015,.003]
                and all(v['seed']==197 for v in record['cells']),'LR grid')
        for cell in record['cells']:
            name = cell['run']
            run = read_run(raw/name/'metrics.jsonl')
            require(run['data']==SOURCE and run['sha256']==cell['metrics_sha256'],name)
            require(run['config']==dict(record['config'],lr=cell['lr'],seed=197),name)
            require(name==f"{label}_197_{cell['lr']}" and len(run['docs'])==60 and
                    sum(d['n_tokens'] for d in run['docs'])==321863,name)
            for key,field in [('nll','nll'),('ppl','ppl'),('train_s','seconds'),('tokens_s','speed')]:
                near(cell[key],run[field])
            near(record['mean_dev_nll'][str(cell['lr'])],run['nll'])
            tuning[name]=run
    _,selected = tuned_index(tuning)
    require(len(selected)==len(records) and len(tuning)==2*len(records),'grid size')
    for label,run in selected.items():
        require(records[label]['lr']==run['config']['lr'],'chosen LR '+label)
        diff = tuning[label+'_197_0.003']['nll']-tuning[label+'_197_0.0015']['nll']
        near(records[label]['high_vs_low_pct'],100*math.expm1(diff))
    return selected


def scale_jobs(raw,plans,configs):
    local = plans/'selection_large.json'
    remote = raw/'scale_selection_gpu.json'
    require(local.is_file()==remote.is_file(), 'incomplete scale selection export')
    if not local.is_file():
        return {}
    records = json.loads(local.read_bytes())
    native = json.loads(remote.read_bytes())
    require(records.keys()==native.keys(),'scale selections differ')
    for name,record in records.items():
        # Linux and Windows expm1 differ by one representable value for narrow.
        other = native[name]
        pct = record['high_vs_low_pct']
        require(record==dict(other,high_vs_low_pct=pct) and
                math.nextafter(pct,-math.inf)<=other['high_vs_low_pct']<=math.nextafter(pct,math.inf),'scale selections differ')
    labels = {k.split('_197_')[0] for k in configs if k.startswith('large_')}
    require(len(labels)==6 and set(records)==labels,'scale labels')
    selected = verify_grid(raw,records)
    for name,row in selected.items():
        require(row['config']==configs[f"{name}_197_{row['config']['lr']}"],'scale config '+name)
    return {f'{name}_{seed}':dict(row['config'],seed=seed,save=True)
            for name,row in selected.items() for seed in MAIN[:2]}


def check(root, history=None, extend=False):
    plans,raw = root/'ops/plans',root/'raw'
    selection = (plans/'selection.json').read_bytes()
    require(sha(selection.replace(b'\r\n',b'\n'))==
            '29c3b18a9ae779ba1555b2cb62095ec3ea3920e5b70fa76e1b074dbe2fd38d85','selection changed')
    records = json.loads(selection)
    selected = verify_grid(raw,records)
    require(len(selected)==14,'d256 grid size')
    configs = expected(selected)
    jobs = json.loads((plans/'jobs.json').read_bytes())
    extra = scale_jobs(raw,plans,configs)
    configs.update(extra)
    order = [k for k in jobs if k in configs]
    require(len(order)==144+len(extra),'missing planned job')
    verify_order(order)
    verify_scale_order(order,best(selected))
    for key,cfg in configs.items():
        script = 'wall_train' if cfg.get('wall_s') else 'train'
        rel = f'cfg/{key}.json'
        require(jobs[key]==[f'src/{script}.py','--config',rel,'--data','D:/MosaicXIII/data',
                            '--out',f'raw/{key}'],key)
        require(json.loads((plans/rel).read_bytes())==cfg,key)
    digests = {cell['run']:cell['metrics_sha256'] for item in records.values() for cell in item['cells']}
    started, completed = [], []
    pending = None
    for row in map(json.loads,(raw/'events.jsonl').read_bytes().splitlines()):
        if row[1] in ('start','end') and row[2].startswith('large_'):
            require(row[2] in configs, 'unregistered scale run '+row[2])
        if row[1]=='start' and row[2] in configs:
            key = row[2]
            require(row[4]==jobs[key],key)
            require(pending is None,'overlapping jobs')
            pending = key,row[0]
            started.append(key)
        elif row[1]=='end' and row[2] in configs:
            key = row[2]
            require(pending and pending[0]==key and row[3]==0,'job end '+key)
            digests[key] = verify_job(raw,key,configs[key],pending[1],row[0])
            completed.append(key)
            pending = None
    require(started==order[:len(started)],'execution order or repeated run')
    count = check_history(history,digests,extend) if history is not None else 0
    return dict(archived=count,tuning=2*len(records),selected=len(selected),winner=best(selected),
                planned=len(configs),started=len(started),completed=len(completed),
                config_sha256=sha(json.dumps(configs,sort_keys=True,separators=(',',':')).encode()))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path,nargs='?',default=Path(__file__).resolve().parents[1])
    p.add_argument('--extend',action='store_true',help='pin newly verified training journals')
    args = p.parse_args()
    print(json.dumps(check(args.root,Path(__file__).with_name('training_hashes.json'),args.extend),indent=2))

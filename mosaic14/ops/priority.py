"""Use the existing worker's skip check to defer unstarted benchmarks.

Only directories mark reservations. Every numeric .rc file remains a real exit
code. The active process is never signalled or replaced. The single queue
chooses the six scale learning rates from completed dev logs and releases the
benchmarks after the twelve resulting training jobs.
"""
import json
from pathlib import Path
import sys
import time

RAW=Path('raw')
PLAN=Path('jobs.json')
DATA='D:/MosaicXIII/data'
NAMES=['large_'+n for n in ('hier_both','flat_both','narrow','wide','two_stage','c_slow')]
HOLD=RAW/'deferred.json'


def replace(path,obj):
    tmp=path.with_suffix('.next14')
    tmp.write_text(json.dumps(obj,indent=2)+'\n')
    tmp.replace(path)


def log(event,names):
    with (RAW/'priority.jsonl').open('a') as f:
        print(json.dumps([time.time(),event,names]),file=f)


def release():
    held=json.loads(HOLD.read_text())
    dest=Path('reservations_released')
    dest.mkdir(exist_ok=True)
    for name in held:
        slot=RAW/(name+'.rc')
        if slot.is_dir():
            if slot.is_symlink() or any(slot.iterdir()):
                raise RuntimeError(name)
            slot.rename(dest/name)
    log('release',held)


def defer():
    plan=json.loads(PLAN.read_text())
    ids=list(plan)
    first=ids.index('large_hier_both_197_0.003')+1
    if ids[-1]!='select_scale' or plan['select_scale']!=['ops/priority.py','select']:
        raise ValueError('missing selection job')
    names=ids[first:-1]
    if len(names)!=71 or not all(n.startswith(('kv_','b_probe_')) or n in ('a_probe','evo_probe') for n in names):
        raise ValueError(names)
    if any((RAW/(n+ext)).exists() for n in names for ext in ('.log','.rc')):
        raise ValueError('refuse to defer a started job')
    if HOLD.exists():
        raise FileExistsError(HOLD)
    replace(HOLD,names)
    try:
        for name in names:
            (RAW/(name+'.rc')).mkdir()
        log('deferred',names)
    except Exception:
        release()
        raise


def schedule(select):
    plan=json.loads(PLAN.read_text())
    if list(plan)[-1]!='select_scale':
        raise ValueError('unexpected plan tail')
    names=json.loads(HOLD.read_text())
    if not all((RAW/(n+'.rc')).is_dir() for n in names):
        raise RuntimeError('reservations incomplete')
    tuning={n:select(RAW,n) for n in NAMES}
    replace(RAW/'scale_selection_gpu.json',tuning)
    new={}
    for seed,group in [(101,NAMES),(113,NAMES[::-1])]:
        for n in group:
            row=tuning[n]
            cfg=dict(row['config'],lr=row['lr'],seed=seed,save=True)
            if cfg['batch']!=16 or cfg['model']['seq']!=512 or cfg['model']['d']!=384:
                raise ValueError(n)
            name=f'{n}_{seed}'
            rel='cfg/'+name+'.json'
            path=Path(rel)
            if name in plan or (path.exists() and json.loads(path.read_text())!=cfg):
                raise ValueError(name)
            replace(path,cfg)
            new[name]=['src/train.py','--config',rel,'--data',DATA,'--out','raw/'+name]
    new['release_benchmarks']=['ops/priority.py','release']
    log('scale_grid_complete',list(new))
    replace(PLAN,{**plan,**new})


if __name__=='__main__':
    action=sys.argv[1]
    if action=='defer':
        defer()
    elif action=='select':
        try:
            sys.path.insert(0,str(Path('src').resolve()))
            from lr_check import select
            schedule(select)
        except Exception:
            if HOLD.exists():
                release()
            raise
    elif action=='release':
        release()
    else:
        raise ValueError(action)

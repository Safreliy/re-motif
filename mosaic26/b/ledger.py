"""Validate the v2 training ledger, replay restarts and specialization decisions."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

FROZEN=json.loads(Path(__file__).with_name('frozen.json').read_text())
CONTROLS=('dense','mid','moe','spec','tree')
SEEDS=(25,26,27)


def require(ok,what):
    if not ok:
        raise ValueError(what)


def variant(cfg):
    if (cfg['kind']=='full' and cfg['transfer']=='shared_aligned' and
            cfg['link']=='residual' and cfg.get('halves') and cfg['depth']==2):
        return 'abc_residual'
    if cfg['kind']!='full':
        return cfg['kind']
    return {False:'ab','independent_aligned':'ab_aligned',
            'shared':'abc_unaligned','shared_aligned':'abc'}[cfg['transfer']]


def replay(rows):
    curve=[]
    edits=[]
    restarts=[]
    wasted=0
    for row in rows:
        if 'restart' in row:
            step=row['restart']
            kept=[r for r in curve if r['step']<=step]
            require(kept and kept[-1]['step']==step,'restart without saved step')
            wasted+=curve[-1]['seconds']-kept[-1]['seconds']
            curve=kept
            edits=[e for e in edits if e['step']<=step]
            restarts.append(step)
        elif 'edit' in row:
            edits.append(row['edit'])
        elif 'step' in row:
            curve.append(row)
    return curve,edits,restarts,wasted


def evolution(edits,steps,layers):
    live=[set() for _ in range(layers)]
    expected=[]
    snapshots=[]
    for j in range(1,5):
        step=max(1,steps*j//6)
        for layer in range(layers):
            expected.append((step,layer,3*j))
    require([(e['step'],e['layer'],e['target']) for e in edits]==expected,
            'missing or duplicated specialization events')
    for e in edits:
        old=live[e['layer']]
        scores=e['scores']
        require(len(scores)==48 and all(math.isfinite(x) and x>=0 for x in scores),'scores')
        ranking=sorted((k for k,s in enumerate(scores) if s>0 and k not in old),
                       key=lambda k:-scores[k])
        require(e['added']==ranking[:e['target']-len(old)],'edge policy')
        old.update(e['added'])
        require(sorted(old)==e['active'],'active mask')
        if e['layer']==layers-1:
            snapshots.append(dict(step=e['step'],edges=[sorted(ids) for ids in live]))
    return snapshots


def read(path,main=True,series='central'):
    blob=path.read_bytes()
    rows=[json.loads(line) for line in blob.splitlines()]
    h,last=rows[0],rows[-1]
    a,cfg=h['args'],h['config']
    kind=variant(cfg)
    seed=int(a['seed'])
    for k in ('train_sha','cal_sha'):
        require(h[k]==FROZEN[k],k)
    required={'train.py','model.py'}
    if kind not in ('dense','moe','wide'):
        required.add('mosaic26.e.reuse')
    specialized=cfg['kind'] in ('spec','full')
    if specialized:
        required.add('mosaic26.a.policy')
        if cfg['halves']:
            required.add('mosaic26.a.halves')
    if cfg['transfer']:
        required.add('mosaic26.c.bank')
    for row in rows:
        if 'config' in row:
            require(row['config']==cfg and row['params']==h['params'],'resume model')
            require(required<=row['code'].keys(),'missing module hash')
            for k,v in row['code'].items():
                require(FROZEN['code'].get(k)==v,k)
            for k in ('train_sha','cal_sha'):
                require(row[k]==h[k],k)
            for k in ('seed','steps','batch','lr','docs','interval'):
                require(row['args'][k]==a[k],k)
    steps,batch,docs,interval=map(int,(a['steps'],a['batch'],a['docs'],a['interval']))
    if main:
        require(seed in ((28,29) if series=='extension' else SEEDS) and (batch,docs,interval)==(32,64,1000),'schedule')
        require(series in ('central','scale','time','ideal','executed','extension'),'series')
        if series=='scale':
            require(cfg['scale'] in (32,48) and kind in ('abc','dense','mid','moe','tree','spec'),'scale')
        else:
            require(cfg['scale']==38,'central width')
        if series in ('central','scale','extension'):
            require(steps==16000,'fixed horizon')
        else:
            require(6<=steps<16000 and kind in (*CONTROLS,'abc','wide'),'short horizon')
        require(float(a['lr'])==.0006 and a['device']=='cuda','optimizer/device')
        require((cfg['scale'],cfg['d'],cfg['layers'],cfg['length'],cfg['depth'],
                 cfg['link'],cfg['reuse'],cfg['halves'])==
                (cfg['scale'],512,10,256,2,'residual' if kind=='abc_residual' else 'sum',True,specialized),'main config')
        require(cfg['kind']=='full' or not cfg['transfer'],'unexpected transfer')
    curve,edits,restarts,wasted=replay(rows)
    require([r['step'] for r in curve]==sorted({min(5,steps),steps,*range(interval,steps+1,interval)}),'steps')
    warm=min(100,max(2,steps//10))
    for r in curve:
        if main:
            i=r['step']
            rate=.0006*min(i/warm,1)*(.55+.45*math.cos(math.pi*max(0,i-warm)/max(1,steps-warm)))
            require(math.isclose(r['lr'], rate, rel_tol=1e-12),'horizon LR')
        require(r['tokens']==r['step']*batch*cfg['length'],'tokens')
        require(len(r['docs'])==docs and abs(mean(r['docs'])-r['cal'])<1e-10,'documents')
        require(all(math.isfinite(r[k]) for k in ('cal','train','norm','tps','seconds')),'finite')
    require(all(a['seconds']<b['seconds'] for a,b in zip(curve,curve[1:])),'clock')
    snapshots=evolution(edits,steps,cfg['layers']) if specialized else []
    require(specialized or not edits,'unexpected edits')
    require(last['unique']==h['params'] and len(bytes.fromhex(last['sha256']))==32,'weights')
    if main:
        records=map(json.loads,Path(__file__).with_name('account.jsonl').read_text().splitlines())
        key='abc' if kind=='abc_residual' else kind
        expected=[r['params'] for r in records if r['config']['scale']==cfg['scale']
                  and variant(r['config'])==key]
        require(expected==[h['params']],'parameter budget')
    return dict(id=kind,series=series if main else 'pilot',seed=seed,params=h['params'],log_sha=hashlib.sha256(blob).hexdigest(),
                weights=last['sha256'],peak=last['peak'],total=last['total'],
                restarts=restarts,wasted_lower_bound=wasted,config=cfg,
                curve=[{k:r[k] for k in ('step','tokens','seconds','cal','train','wall')} for r in curve],
                snapshots=snapshots)


def selection(runs):
    runs=[r for r in runs if r['series']=='central' and r['id'] in CONTROLS]
    index={(r['id'],r['seed']):r for r in runs}
    require(len(index)==len(runs),'duplicate run')
    keys=[(k,s) for k in CONTROLS for s in SEEDS]
    if not all(key in index for key in keys):
        return None
    scores={k:mean(index[k,s]['curve'][-1]['cal'] for s in SEEDS) for k in CONTROLS}
    return dict(winner=min(scores,key=lambda k:(scores[k],k)),scores=scores,
                seconds=sum(index[key]['curve'][-1]['seconds'] for key in keys))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('paths',nargs='+',type=Path)
    p.add_argument('--pilot',action='store_true')
    p.add_argument('--series',default='central')
    a=p.parse_args()
    runs=[read(path,not a.pilot,a.series) for path in a.paths]
    print(json.dumps(dict(runs=runs,selection=None if a.pilot else selection(runs)),indent=2))

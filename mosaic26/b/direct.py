"""Check the short member and the 16k anchor of each scheduled comparison."""
import json
from .extension import ROOT, lock
from .ledger import CONTROLS, read, require


def plans(winner, root=ROOT):
    require(winner in CONTROLS, 'unknown winner')
    jobs = {}
    for control in dict.fromkeys(('dense', winner)):
        path = root/'plans'/f'{control}25.json'
        plan = json.loads(path.read_text())
        for series, metric, suffix in [('time','train_seconds','time'),('ideal','ideal','flop')]:
            pair, = [p for p in plan['plans'] if p['metric']==metric]
            runs = pair['runs']
            require(len(runs)==2 and sum(r['reuse'] for r in runs)==1, 'single anchor')
            i = next(j for j,r in enumerate(runs) if not r['reuse'])
            names = ('abc',control)
            job = (f'main-{names[i]}-{suffix}-25' if control=='dense'
                   else f'direct-{control}-{suffix}-25')
            for name,r,source in zip(names,runs,plan['observed'],strict=True):
                log = root/'main'/f'main-{name}-25'/source['log'].split('/')[-1]
                origin = read(log)
                require(origin['id']==name and origin['seed']==25 and
                        origin['weights']==source['weights'] and
                        origin['curve'][-1]['seconds']==source['train_seconds'], 'plan source')
                require(r['steps']==round(16000*pair['budget']/source[metric])
                        and r['reuse']==(r['steps']==16000), 'plan horizon')
            jobs[job] = (series,names[i],25,runs[i]['steps'],f'main-{names[1-i]}-25')
    return jobs


def check(job, run, expected):
    require(job in expected, 'unplanned direct job')
    require((run['series'],run['id'],run['seed'],run['curve'][-1]['step'])==
            expected[job][:4], 'direct series, architecture, seed or horizon')


def verify_direct(job, run):
    winner = 'dense' if job.startswith('main-') else lock()['winner']
    check(job,run,plans(winner))


if __name__=='__main__':
    for winner in CONTROLS:
        expected = plans(winner)
        require(len(expected)==(2 if winner=='dense' else 4), 'duplicate pair')
        for job,(series,name,seed,n,anchor) in expected.items():
            run = dict(series=series,id=name,seed=seed,curve=[dict(step=n)])
            check(job,run,expected)
            for patch in [dict(curve=[dict(step=n+1)]),dict(seed=26),dict(id='wide'),
                          dict(series='central')]:
                try:
                    check(job,dict(run,**patch),expected)
                except ValueError:
                    continue
                raise AssertionError(patch)
        print(winner,expected)

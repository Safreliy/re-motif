"""Count optimizer calls once per batched job. Audit scheduled overlap across queues."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

if __package__:
    from . import recount, verify_queues
else:
    import recount, verify_queues

DOCS = Path(__file__).resolve().parents[2]/'docs'/'mosaic3'


def ledger(root):
    frozen = json.loads((DOCS/'freeze-queues.json').read_bytes())
    report, cross, identities = {}, defaultdict(Counter), defaultdict(set)
    signatures = {}
    for name in verify_queues.QUEUES:
        folder = root/name
        jobs = json.loads((folder/f'{name}.json').read_bytes())
        plan = verify_queues.validate(name,jobs)
        recount.check(plan==frozen[name],'wrong queue '+name)
        expected = Counter((j['id'],t) for j in jobs for t in j['tasks'])
        rows = defaultdict(list)
        for r in recount.read_jobs(folder):
            rows[r['config']['id']].append(r)
        seen = Counter((k,r['task']) for k,g in rows.items() for r in g)
        recount.check(seen==expected and max(seen.values())==1,'bad keys '+name)
        counts = Counter(records=len(seen),jobs=len(rows),duplicate_keys=0)
        source = {}
        for j in jobs:
            key = j['id']
            g = sorted(rows[key],key=lambda x:x['task'])
            cfg = g[0]['config']
            recount.check(all(r['config']==cfg and r['steps']==j['steps'] for r in g),key)
            phase = 'source' if cfg.get('pretrain') else 'adapt'
            counts[phase+'_steps'] += j['steps']
            counts[phase+'_jobs'] += 1
            counts[phase+'_rows'] += len(g)
            counts['task_steps'] += j['steps']*len(g)
            if phase=='adapt':
                counts['predictions'] += sum(r['n'] for r in g)
            identities[(key,phase)].add(name)
            # IDs and reporting switches have no effect on optimization.
            normalized = {k:v for k,v in cfg.items() if k not in
                          ('id','source','family','examples','bench','export','store','common_init','quantize')}
            normalized['common_init'] = bool(cfg.get('common_init'))
            if cfg.get('source'):
                normalized['source_bytes'] = source[cfg['source']]
            if phase=='source':
                source[key] = recount.sha((folder/'libraries'/(key+'.json')).read_bytes())
            sig = json.dumps(normalized,sort_keys=True)
            output = (source[key] if phase=='source' else tuple(r['pred_hash'] for r in g))
            if sig in signatures:
                first,prior = signatures[sig]
                bucket = cross[f'{first} -> {name}']
                bucket[phase+'_jobs'] += 1
                bucket[phase+'_steps'] += j['steps']
                bucket[phase+'_rows'] += len(g)
                if phase=='adapt':
                    bucket['predictions'] += sum(r['n'] for r in g)
                bucket[phase+'_identical_jobs'] += int(output==prior)
            else:
                signatures[sig] = name,output
        counts['steps'] = counts['source_steps']+counts['adapt_steps']
        for k in ('source_steps','adapt_steps','adapt_rows','jobs'):
            recount.check(plan[k]==counts[k],k)
        recount.check(counts['source_jobs']==plan['libraries'],'source_jobs')
        report[name] = counts
    return dict(queues=report,total=sum(report.values(),Counter()),
                reused_job_names=sum(len(v)>1 for v in identities.values()),
                repeats_by_first_queue=cross,repeated=sum(cross.values(),Counter()))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operator',type=Path)
    print(json.dumps(ledger(parser.parse_args().operator),indent=2))

"""Archive a finished queue as one lossless JSONL, plus selected maps and library files."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
from statistics import mean
import zipfile


def lines(paths):
    return b''.join(p.read_bytes().strip()+b'\n' for p in paths)


def pack(root, queue):
    jobs = json.loads(queue.read_bytes())
    monitor = root/(queue.stem+'.monitor.json')
    status = json.loads(monitor.read_bytes())
    if not status['complete']:
        raise ValueError('Incomplete run')
    logs = sorted((root/'logs').glob('*.json'))
    rows = [json.loads(p.read_bytes()) for p in logs]
    expected = {job['id']+'_'+str(t) for job in jobs for t in job.get(
        'tasks',list(range(12,16)) if job['dataset']=='cifar' else [-1])}
    assert {r['id'] for r in rows}==expected
    groups = {r['config']['id']:r for r in rows}
    assert len(groups)==len(jobs)
    assert all(r['n']==sum(map(sum,r['cm'])) and r['acc']==r['correct']/r['n'] for r in rows)
    details = [dict(job=k,steps=r['steps'],tasks=r['batch_tasks'],train_s=r['train_s'])
               for k,r in groups.items()]
    summary = dict(jobs=len(groups),records=len(rows),steps=sum(d['steps'] for d in details),
                   task_steps=sum(d['steps']*d['tasks'] for d in details),
                   train_s=sum(d['train_s'] for d in details),pid=status['pid'],
                   elapsed=status['end']-status['start'],
                   util=mean(r[1] for r in status['samples']) if status['samples'] else None)
    print(summary)
    text = lines(logs)
    with zipfile.ZipFile(root.with_suffix('.zip'),'w',compression=zipfile.ZIP_DEFLATED) as f:
        f.writestr('logs.jsonl.gz',gzip.compress(text,compresslevel=6,mtime=0))
        f.write(monitor,monitor.name)
        f.write(queue,queue.name)
        f.writestr('summary.json',json.dumps(dict(**summary,sha256=hashlib.sha256(text).hexdigest()),indent=1)+'\n')
        models = sorted((root/'models').glob('*.json'))
        assert {p.name for p in models} == {r['model'] for r in rows if r['model']}
        if models:
            f.writestr('models.jsonl.gz',gzip.compress(lines(models),compresslevel=6,mtime=0))
        for p in sorted((root/'libraries').glob('*.json')):
            f.write(p,p.relative_to(root))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('run',type=Path)
    parser.add_argument('queue',type=Path)
    args = parser.parse_args()
    pack(args.run,args.queue)

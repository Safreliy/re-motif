"""Create a deterministic checksum catalog and detect truncated or stale job exports."""
import argparse
import csv
import json
from pathlib import Path

from .archive import digest


def timeline(root):
    start={}
    jobs=[]
    for e in map(json.loads,(root/'events.jsonl').read_text(encoding='utf8').splitlines()):
        if 'args' in e:
            start[e['job']]=e
        if 'result' not in e:
            continue
        j=e['job']
        first=start.pop(j)
        log=root/'jobs'/(j+'.log')
        cmd=root/'jobs'/(j+'.job')
        status=root/'jobs'/(j+('.done' if e['result']==0 else '.fail'))
        if json.loads(cmd.read_text(encoding='utf8'))!=first['args'] or int(status.read_text())!=e['result']:
            raise ValueError('changed job '+j)
        jobs.append(dict(job=j,start_utc_s=first['time'],end_utc_s=e['time'],
                         duration_s=round(e['time']-first['time'],3),pid=first['pid'],
                         exit_code=e['result'],log_sha256=digest(log),
                         argv=json.dumps(first['args'],ensure_ascii=False)))
    return jobs,start


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--queue',type=Path)
    p.add_argument('--results',type=Path)
    args=p.parse_args()
    if args.queue:
        jobs,pending=timeline(args.queue)
        with (args.queue/'jobs.csv').open('w',encoding='utf8',newline='') as f:
            out=csv.DictWriter(f,fieldnames=list(jobs[0]))
            out.writeheader()
            out.writerows(jobs)
        print(len(jobs),'finished, failures',[j['job'] for j in jobs if j['exit_code']], 'running',list(pending))
    if args.results:
        target=args.results/'SHA256SUMS'
        lines=[digest(f)+'  '+f.relative_to(args.results).as_posix()
               for f in sorted(args.results.rglob('*')) if f.is_file() and f!=target]
        target.write_bytes(('\n'.join(lines)+'\n').encode())
        print(len(lines),target)


if __name__=='__main__':
    main()

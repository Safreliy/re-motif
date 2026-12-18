"""Read-only audit of XVIII operator events, actual launches and final mirror."""
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys


def utc(t):
    return datetime.fromtimestamp(t, timezone.utc).isoformat(timespec='milliseconds').replace('+00:00', 'Z')


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(root):
    stop = read(root / 'stop.json')
    require(stop['stop'] and stop['owner_or_children'] == stop['project_python'] == 0, 'live processes')
    require(stop['free_c_bytes'] >= 10 * 2**30, 'final disk reserve')
    require(datetime.fromisoformat(stop['utc'].replace('Z','+00:00')) <
            datetime(2026,12,18,12,3,21,tzinfo=timezone.utc), 'deadline')
    for file,key in [('worker.jsonl','worker_sha256'), ('sealed-result.json','sealed_sha256')]:
        require(digest(root / file) == stop[key], file)
    require(not any(p.suffix.lower() in {'.bin','.pt','.pth','.tmp','.part','.safetensors'}
                    for p in root.rglob('*')), 'weights or data in mirror')
    frozen = read(root/'freeze.json')['jobs']
    jobs = []
    rows = []
    active = None
    start = prior_end = None
    previous = 0
    seen = set()
    for e in map(json.loads,(root/'worker.jsonl').read_text().splitlines()):
        now = e['t']
        require(previous <= now and e['owner'] == stop['owner'] and e['free'] >= 10, 'event')
        previous = now
        if 'start' in e:
            job = e['start']
            active_id = job['id']
            require(active is None and active_id not in seen, 'overlapping or duplicate launch')
            seen.add(active_id)
            jobs.append(job)
            start = now
            pid = None
            active = active_id
            lowest = e['free']
            gap = round(now - prior_end,3) if prior_end is not None else ''
        elif 'active' in e:
            require(active and e['active'] == active and pid in (None,e['pid']), 'heartbeat')
            pid = e['pid']
            lowest = min(lowest,e['free'])
        elif 'end' in e:
            require(active and e['end'] == active and pid, 'unexpected exit')
            prior_end = now
            result = root / active / 'result.json'
            stdout = root / 'stdout' / (active+'.txt')
            require(result.is_file() or stdout.is_file(), active+' output missing')
            record = read(result) if result.is_file() else {}
            if record:
                args = read(root / active / 'args.json')
                require(record['tokens'] == record['step']*args['context']*args['batch'], active+' tokens')
                require(record['seconds'] <= now-start+.1, active+' clock')
                if args['save']:
                    c = record['checkpoint_space']
                    require(c['required_exclusive'] < c['free_before'] and
                            c['file_bytes'] <= c['free_before'] - (10 << 30), active+' reserve')
            duration = round(now-start,3)
            rows.append(dict(id=active,pid=pid,start_utc=utc(start),end_utc=utc(now),
                             code=e['code'],process_s=duration,preceding_gap_s=gap,
                             min_sampled_free_gib=round(min(lowest,e['free']),6),
                             trainer_s=record.get('seconds',''),steps=record.get('step',''),
                             tokens=record.get('tokens',''),checkpoint_bytes=record.get(
                                 'checkpoint_space',{}).get('file_bytes','')))
            active = None
        else:
            require(e.get('idle') and active is None, 'unexpected worker state')
    require(active is None, 'unfinished job')
    require([j for j in jobs if '--save' in j['args']] == frozen, 'actual jobs differ from freeze')
    require([j['id'] for j in jobs[-5:]] ==
            ['db_pair','eval_smoke','eval_weights','eval_dev','eval_sealed'], 'final stage order')
    require([row['id'] for row in rows if row['code']] == ['dg_n','dg_m','dg_w'], 'unexpected exit codes')
    checks = read(root/'weights-manifest.json')['models']
    for stage in ['smoke','dev','sealed']:
        text = (root / 'stdout' / f'eval_{stage}.txt').read_text()
        require('verified 293724161 '+checks['b180712']['sha256'] in text, stage+' transport')
    abba = (root / 'stdout/db_pair.txt').read_text().splitlines()
    require(json.loads(abba[-1])['unchanged'], 'benchmark changed checkpoint')
    return rows


if __name__ == '__main__':
    records = audit(Path(__file__).resolve().parents[1] / 'runs')
    out = csv.DictWriter(sys.stdout, fieldnames=list(records[0]),lineterminator='\n')
    out.writeheader()
    out.writerows(records)

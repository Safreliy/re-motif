"""Reconcile the offline queue and monitoring records, without polling the host."""
import ast
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

from audit_splits import require


def audit(root):
    def read(name):
        return json.loads((root/name).read_bytes())

    def iso(t):
        return datetime.fromtimestamp(t, timezone.utc).isoformat()

    runner, stop, check = map(read, ['runner.json', 'stopped.json', 'shutdown.json'])
    ledger, stages = read('ledger.json'), read('stages.json')
    rows = [ast.literal_eval(line) for line in (root/'runner.log').read_text().splitlines()]
    require(len(rows) == len(ledger['plans']) == 128, 'launch count')
    require(runner['pid'] == stop['pid'] == 25228, 'dispatcher')
    finish = runner['start']
    successful, failed = [], []
    seconds = {'r0': 0., 'r1': 0.}
    for row in rows:
        name = Path(row['plan']).stem
        require(finish <= row['start'] < row['end'], name)
        finish = row['end']
        path = 'p12.original' if row['code'] and name == 'p12' else row['plan']
        require(hashlib.sha256((root/path).read_bytes()).hexdigest() == row['sha256'], path)
        key = name + ('.first_failure' if row['code'] else '')
        record = ledger['plans'][key]
        require(all(record[k] == row[k] for k in ('start','end','code','pid')), key)
        require(record['wall_s'] == finish - row['start'], key)
        if name[:2] in seconds:
            seconds[name[:2]] += record['wall_s']
        if row['code']:
            require(name not in successful, name)
            failed.append(name)
        else:
            successful.append(name)
    require(failed == ['a13','p12'] and set(failed) <= set(successful), 'retry')
    require(len(set(successful)) == len(successful) == 126, 'unique completions')
    require(set(successful) == {p.stem for p in root.glob('*.plan')}, 'unresolved plans')
    require([k for k in successful if k in stages] == list(stages), 'test queue')
    require(successful[-10:] == 'r03 r04 r10 r11 r12 r13 r14 r00 r01 r02'.split(), 'repeat order')
    for k, value in seconds.items():
        require(abs(check['replicas'][k]['wall_s'] - value) < 1e-6, k)
    times = [r[0] for r in read('monitor_25228.json')]
    require(len(times) == ledger['all']['samples'] == 3028, 'samples')
    require(all(0 < b-a < 5 for a,b in zip(times,times[1:])), 'sampling gaps')
    require(times[-1] == ledger['last'] and finish < times[-1] < stop['end'] < runner['deadline'], 'end')
    require([iso(t) for t in (finish,times[-1],stop['end'])] ==
            [check[k] for k in ('last_job_end','last_sample','stopped')], 'timestamps')
    require(datetime.fromisoformat(check['checked']).timestamp() > stop['end'], 'operator check')
    require(check['pids_checked'] == [23044,runner['pid'],rows[-1]['pid']] and
            check['alive'] == 0 and check['local_transfers'] == [], 'operator record')
    return dict(launches=len(rows), successful=len(successful), retried=failed, official=len(stages),
                samples=len(times), final_job=successful[-1], end_utc=iso(finish),
                last_sample_utc=iso(times[-1]), stopped_utc=iso(stop['end']),
                operator_record={k:check[k] for k in ('checked','pids_checked','alive','local_transfers')})


if __name__ == '__main__':
    print(json.dumps(audit(Path(sys.argv[1])), indent=2))

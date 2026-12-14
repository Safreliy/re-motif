"""Cross-check the replay log against the archived manifests without Torch."""
from collections import Counter
from pathlib import Path
from zipfile import ZipFile
import gzip
import hashlib
import json
import sys


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(root):
    plan = read(root/'replica.plan')
    assert sha(Path(__file__).with_name('replica.py')) == plan['script']
    report = read(root/'replica.json')
    assert report['lock'] == sha(root/'lock.json')
    assert sha(root/'replica.plan') == read(root/'replica.done')['sha256']
    assert read(root/'replica.done')['code'] == 0
    lock = read(root/'lock.json')
    steps = report['steps']
    assert len(steps) % 3 == 0 and steps
    seeds = len(steps) // 3
    assert report.get('stop', {}).get('next_seed', 32) == seeds
    previous = report['start']
    assert previous >= read(root/'campaign_end.json')['end']
    count = Counter()
    seconds = Counter()
    mismatches = []
    with ZipFile(root/'schedule.zip') as z:
        for i, step in enumerate(steps):
            prefix = ('ms','m20s','m100s')[i%3]
            name = f'{prefix}{i//3:02}'
            path = name+'.plan'
            assert step['plan'] == path and step['code'] == 0
            assert previous <= step['start'] < step['end'] <= report['end']
            previous = step['end']
            seconds[prefix] += previous-step['start']
            raw = z.read(path)
            assert lock['plans'][path] == step['sha256'] == hashlib.sha256(raw).hexdigest()
            with gzip.open(root/(name+'.artifacts.json.gz')) as file:
                manifest = json.load(file)
            ext = ['.pt'] if prefix == 'ms' else ['.pt','.npz']
            expected = {job['name']+suffix for job in json.loads(raw)['jobs'] for suffix in ext}
            assert expected == set(step['hashes'])
            for key,h in step['hashes'].items():
                count[Path(key).suffix] += 1
                if h != manifest[key][1]:
                    diff = step['unequal'][key]
                    assert (diff['old'],diff['new']) == (manifest[key][1],h)
                    mismatches.append(key)
            mismatches.extend(k for k in step['unequal'] if k.endswith('.json'))
    assert report['end'] <= plan['deadline']
    return dict(seeds=seeds,plans=len(steps),counts=count,seconds=seconds,
                start=report['start'],end=report['end'],unequal=mismatches,
                report_sha256=sha(root/'replica.json'))


if __name__ == '__main__':
    result = verify(Path(sys.argv[1]))
    print(json.dumps(result,indent=1))
    if result['unequal']:
        raise SystemExit('inspect differing files in replica.json')

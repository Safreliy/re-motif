"""Run after ops/stage.py. Check the staged tree against the archived GPU inventory."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

HOST_LF = '1a494340756999a331a55e30ad57430dedece5eaadb705e3ad3c6f1e7b52c347'
OMITTED = {'src/'+name for name in ('a_configs.py','b_configs.py','holdout.py',
           'bench/test_bench.py','test_adaptive.py','test_heterogeneous.py')}


def check(runtime, raw):
    manifest = (raw/'host-1797419662.json').read_bytes().replace(b'\r\n',b'\n')
    if sha256(manifest).hexdigest() != HOST_LF:
        raise ValueError('host manifest changed')
    files = json.loads(manifest)['source_sha256']
    for name in sorted(files.keys()-OMITTED):
        if sha256((runtime/name).read_bytes()).hexdigest() != files[name]:
            raise ValueError('runtime mismatch '+name)
    checked = []
    for path in sorted(raw.glob('b_*/metrics.jsonl')):
        with path.open() as f:
            cfg = json.loads(next(f))['config']['model']
        if cfg['kind'] != 'hetero':
            continue
        if cfg['options'].get('align_channels',False) != path.parent.name.startswith('b_aligned_'):
            raise ValueError('unexpected initialization '+path.parent.name)
        checked.append(path.parent.name)
    return dict(verified=len(files.keys()-OMITTED),excluded=sorted(OMITTED),b_runs=checked)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runtime',type=Path)
    parser.add_argument('--raw',type=Path,default=Path(__file__).resolve().parents[1]/'raw')
    args = parser.parse_args()
    print(json.dumps(check(args.runtime,args.raw),indent=2))

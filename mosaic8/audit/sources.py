"""Match the staged code bytes to the locked manifest using Git objects only."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess

from .confirmatory import lock_record

MODULES = ('runtime','bank','train','data','search','inference')


def verify(frozen, refs):
    if set(refs) != set(MODULES):
        raise ValueError('specify one commit per module')
    result = {}
    for module in MODULES:
        ref = refs[module]
        if ref != 'HEAD' and not re.fullmatch('[0-9a-f]{7,40}',ref):
            raise ValueError('expected a Git SHA or HEAD')
        commit = subprocess.check_output(['git','rev-parse','--verify',ref+'^{commit}'],text=True).strip()
        prefix = 'mosaic8/' + module + '/'
        group = result[module] = dict(commit=commit, total=0, python=0, mismatched=[])
        for name, sha in frozen['files'].items():
            if not name.startswith(prefix):
                continue
            payload = subprocess.run(['git','cat-file','blob',commit+':'+name],capture_output=True)
            group['total'] += 1
            group['python'] += int(name.endswith('.py'))
            if payload.returncode or hashlib.sha256(payload.stdout).hexdigest()!=sha:
                group['mismatched'].append(name)
        if not group['python']:
            raise ValueError('no Python sources for '+module)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest',type=Path)
    parser.add_argument('--published-sha',required=True)
    parser.add_argument('--refs',type=Path,help='Optional JSON object mapping module to Git SHA')
    args = parser.parse_args()
    refs = (json.loads(args.refs.read_text(encoding='utf8')) if args.refs
            else {module:'HEAD' for module in MODULES})
    result = verify(lock_record(args.manifest,args.published_sha),refs)
    print(json.dumps(result,indent=2,sort_keys=True))
    if any(record['mismatched'] for record in result.values()):
        raise SystemExit(1)


if __name__=='__main__':
    main()

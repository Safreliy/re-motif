"""Verify committed Python sources in an isolated temporary tree, offline."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def git(*args):
    return subprocess.check_output(['git', *args])


def sources(revisions):
    files = {}
    total = 0
    for rev in revisions:
        sha = git('rev-parse', '--verify', '--end-of-options', rev+'^{commit}').decode().strip()
        print('commit', sha, flush=True)
        for line in git('ls-tree', '-rzl', sha, '--', 'mosaic17/').split(b'\0'):
            if not line:
                continue
            meta, name = line.split(b'\t', 1)
            path = Path(name.decode())
            if path.suffix != '.py' and path.as_posix() != 'mosaic17/eval/pins.json':
                continue
            mode, kind, oid, size = meta.split()
            if mode not in (b'100644', b'100755') or kind != b'blob' or '..' in path.parts:
                raise ValueError(path)
            if path in files:
                if files[path] != oid:
                    raise ValueError(f'Conflicting versions of {path}')
                continue
            total += int(size)
            if total > 16 * 1024**2:
                raise ValueError('Source limit exceeded')
            files[path] = oid
    if not files:
        raise ValueError('No Python files in mosaic17/')
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('commits', nargs='*', default=['HEAD'])
    parser.add_argument('--test', action='append', default=[], help='unittest module from mosaic17/')
    args = parser.parse_args()
    files = sources(args.commits)
    scratch = Path('scratch')
    scratch.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch) as tmp:
        digest = hashlib.sha256()
        for path, oid in sorted(files.items()):
            data = git('cat-file', 'blob', oid.decode())
            if path.suffix == '.py':
                compile(data, str(path), 'exec')
            digest.update(path.as_posix().encode()+b'\0'+hashlib.sha256(data).digest())
            target = Path(tmp)/path
            target.parent.mkdir(exist_ok=True, parents=True)
            target.write_bytes(data)
        print(len(files), 'files checked, SHA256', digest.hexdigest(), flush=True)
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='1',
                   MKL_NUM_THREADS='1', CUDA_VISIBLE_DEVICES='', PYTHONPATH='')
        if args.test:
            subprocess.run([sys.executable, '-B', '-m', 'unittest', '-v', *args.test],
                           cwd=Path(tmp)/'mosaic17', env=env, check=True)


if __name__ == '__main__':
    main()

"""Verify Python sources from commits or a local snapshot in an isolated temporary tree, offline."""
import argparse
import hashlib
import os
import json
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
        for line in git('ls-tree', '-rzl', sha, '--', 'mosaic18/').split(b'\0'):
            if not line:
                continue
            meta, name = line.split(b'\t', 1)
            path = Path(name.decode())
            if path.suffix.lower() in ('.bin', '.pt', '.pth', '.safetensors', '.ckpt', '.pyc', '.log', '.idx'):
                raise ValueError(f'Unexpected tracked artifact: {path}')
            if path.suffix != '.py' and path.name not in ('pins.json','start.cmd'):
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
        raise ValueError('No Python files in mosaic18/')
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('commits', nargs='*', default=['HEAD'])
    parser.add_argument('--test', action='append', default=[], help='unittest module from mosaic18/')
    parser.add_argument('--snapshot', type=Path, help='local mosaic18 directory instead of Git')
    parser.add_argument('--manifest', type=Path, help='GPU package or freeze JSON with SHA256 per path')
    args = parser.parse_args()
    expected = {}
    if args.manifest:
        manifest = json.loads(args.manifest.read_text(encoding='utf-8-sig'))
        expected = manifest.get('package', manifest)
        if not isinstance(expected,dict) or 'mosaic18/train.py' not in expected:
            parser.error('Expected a package including mosaic18/train.py')
    if args.snapshot:
        files = {}
        for path in args.snapshot.rglob('*'):
            if path.is_symlink():
                raise ValueError(path)
            if path.is_file() and (path.suffix == '.py' or path.name in ('pins.json','start.cmd')):
                files[Path('mosaic18') / path.relative_to(args.snapshot)] = path
        if not files:
            parser.error('No source files in snapshot')
    else:
        files = sources(args.commits)
    scratch = Path('scratch')
    scratch.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch) as tmp:
        digest = hashlib.sha256()
        actual = {}
        for path, oid in sorted(files.items()):
            data = oid.read_bytes() if args.snapshot else git('cat-file', 'blob', oid.decode())
            if path.suffix == '.py':
                compile(data, str(path), 'exec')
            digest.update(path.as_posix().encode()+b'\0'+hashlib.sha256(data).digest())
            actual[path.as_posix()] = hashlib.sha256(data).hexdigest()
            target = Path(tmp)/path
            target.parent.mkdir(exist_ok=True, parents=True)
            target.write_bytes(data)
        if expected:
            bad = [p for p,h in expected.items() if p not in actual or actual[p]!=h]
            if bad:
                raise ValueError('Missing or different package files: '+', '.join(bad))
            print(len(expected), 'package hashes matched', flush=True)
        print(len(files), 'files checked, SHA256', digest.hexdigest(), flush=True)
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='1',
                   MKL_NUM_THREADS='1', CUDA_VISIBLE_DEVICES='', PYTHONPATH=str(Path(tmp).resolve()))
        if args.test:
            subprocess.run([sys.executable, '-B', '-m', 'unittest', '-v', *args.test],
                           cwd=Path(tmp)/'mosaic18', env=env, check=True)


if __name__ == '__main__':
    main()

"""Read-only check of installed code hashes against the clean source archive."""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import sys


def dependencies(root):
    files = {}
    for path in (root / 'mosaic19').rglob('*.py'):
        name = '.'.join(path.relative_to(root).with_suffix('').parts)
        files[name.removesuffix('.__init__')] = path
    todo = ['mosaic19.protocol.final_sql', 'mosaic19.model19.frozen',
            'mosaic19.inference.frozen', 'mosaic19.protocol.bootstrap']
    visited = set()
    while todo:
        name = todo.pop()
        if name in visited or name not in files:
            continue
        visited.add(name)
        path = files[name]
        package = name if path.name == '__init__.py' else name.rpartition('.')[0]
        imports = []
        for node in ast.walk(ast.parse(path.read_text('utf-8-sig'))):
            if isinstance(node, ast.Import):
                imports.extend(x.name for x in node.names)
            if isinstance(node, ast.ImportFrom):
                base = importlib.util.resolve_name('.'*node.level + (node.module or ''), package)
                imports.append(base)
                imports.extend(base+'.'+x.name for x in node.names)
            if isinstance(node, ast.Call) and getattr(node.func, 'attr', getattr(node.func, 'id', '')) in {'import_module','__import__'}:
                raise ValueError(f'Review dynamic import in {path}')
        for target in [name, *imports]:
            if target.startswith('mosaic19.'):
                parts = target.split('.')
                todo.extend('.'.join(parts[:n]) for n in range(1,len(parts)+1))
    return sorted(files[name].relative_to(root).as_posix() for name in visited)


def check(root, manifest):
    meta = manifest['freeze_before_open']
    installed = meta['installed_code_sha256']
    delta = {}
    for key, digest in installed.items():
        path = (root / key).resolve()
        if not path.is_relative_to(root / 'mosaic19'):
            raise ValueError(key)
        actual = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
        if actual != digest:
            delta[key] = actual
    if delta != meta['offline_differences']:
        raise ValueError('Archive hashes differ from manifest')
    paths = dependencies(root)
    unverified = set(paths).difference(installed) | set(paths).intersection(delta)
    marker = 'mosaic19/adapters/__init__.py'
    if marker in unverified and marker not in installed and (root/marker).read_bytes()==b'':
        print('Archive-only empty package marker, namespace package on host:',marker)
        unverified.remove(marker)
        paths.remove(marker)
    if unverified or len(paths)<4:
        raise ValueError(f'Unverified dependencies: {sorted(unverified)}')
    print(f'{len(installed)} installed modules, {len(delta)} offline differences, {len(paths)} verified static dependencies')
    return paths


if __name__=='__main__':
    check(Path.cwd().resolve(),json.loads(Path(sys.argv[1]).read_bytes()))

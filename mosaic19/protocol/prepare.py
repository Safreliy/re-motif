"""Generate pilot on host from publicly released CPython sources, no imports from data."""
import ast
import hashlib
import json
import sys
import sysconfig
from pathlib import Path

SPLITS = ('train', 'calibration', 'dev', 'test')


def sha(data):
    return hashlib.sha256(data).hexdigest()


def sources():
    lib = Path(sysconfig.get_path('stdlib'))
    docs, code = [], []
    seen = set()
    for f in sorted(lib.glob('*.py'), key=lambda f: sha(('1901/' + f.name).encode())):
        if f.name.startswith(('_', 'sitecustomize', 'usercustomize')):
            continue
        raw = f.read_bytes()
        tree = ast.parse(raw)
        doc = ast.get_docstring(tree) or ''
        if len(doc) >= 800:
            group, text = docs, doc
        else:
            body = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))]
            if not body:
                continue
            group = code
            text = '\n'.join(raw.decode('utf-8-sig').splitlines()[body[0].lineno-1:])
        text = text.strip()[:4096]
        if len(text) < 800:
            continue
        words = text.split()
        keys = {tuple(words[i:i+20]) for i in range(len(words)-19)}
        if keys & seen:
            continue
        seen.update(keys)
        group.append(dict(source='Lib/'+f.name, source_sha256=sha(raw),
                          domain='docs' if group is docs else 'python',
                          text=text, sha256=sha(text.encode())))
    return docs, code


def write(groups, root=Path('.'), name='pilot'):
    data, summaries = root/'data', root/'summaries'
    for p in (data, summaries):
        p.mkdir(exist_ok=True, parents=True)
    manifest = dict(python=sys.version, seed=1901, files={}, docs=[])
    bins = [[] for _ in SPLITS]
    for group in groups:
        for i, row in enumerate(group):
            bins[(0,1,2,3,0,0,0,0)[i % 8]].append(row)
    for k, (split, rows) in enumerate(zip(SPLITS, bins), 1):
        by_domain = {}
        for r in rows:
            by_domain.setdefault(r['domain'], []).append(r)
        rows = [g[i] for i in range(len(rows)) for g in by_domain.values() if i < len(g)]
        if len(rows) < (8 if k == 1 else 4):
            raise ValueError(split)
        for i, row in enumerate(rows):
            row.update(id=k*100000+i+(50000 if name == 'prose' else 0), split=split)
            manifest['docs'].append({a:b for a,b in row.items() if a != 'text'})
        payload = ''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in rows).encode()
        path = data/(split+'.jsonl')
        manifest['files'][split] = dict(n=len(rows), sha256=sha(payload))
        if path.exists() and path.read_bytes() != payload:
            raise ValueError(f'changed corpus {path}')
        path.write_bytes(payload)
    (summaries/(name+'.json')).write_text(json.dumps(manifest, indent=2), encoding='utf8')
    print(manifest['files'])


if __name__ == '__main__':
    write(sources())

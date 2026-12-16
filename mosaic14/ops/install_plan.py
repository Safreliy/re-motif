"""Install only new config files, then atomically commit the ordered job list."""
import json
from pathlib import Path
import re
import zipfile


def install(path):
    old = Path('jobs.json')
    before = json.loads(old.read_text()) if old.exists() else {}
    with zipfile.ZipFile(path) as z:
        data = z.read('jobs.json')
        jobs = json.loads(data)
        if list(before.items()) != list(jobs.items())[:len(before)]:
            raise ValueError("manifest is append only")
        Path('cfg').mkdir(exist_ok=True)
        for name, args in jobs.items():
            if not re.fullmatch('[A-Za-z0-9_-][A-Za-z0-9_.-]*',name):
                raise ValueError(name)
            if '--config' not in args:
                continue
            rel = 'cfg/'+name+'.json'
            if args[args.index('--config')+1]!=rel:
                raise ValueError(args)
            body=z.read(rel)
            cfg=json.loads(body)
            target=Path(rel)
            if target.exists():
                if json.loads(target.read_text()) != cfg:
                    raise ValueError('config changed: '+name)
            else:
                tmp=target.with_suffix('.tmp')
                tmp.write_bytes(body)
                tmp.replace(target)
        tmp=old.with_suffix('.tmp')
        tmp.write_bytes(data)
        tmp.replace(old)
    print(len(before), '->', len(jobs), 'jobs')


if __name__ == '__main__':
    install('plan.zip')

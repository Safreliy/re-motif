"""Submit a Python argv list to the local single-GPU queue."""
import json
from pathlib import Path
import re
import sys
import tempfile


def submit(name,args,root=Path('jobs')):
    if not re.fullmatch('[a-zA-Z0-9_-]+', name) or not args:
        raise ValueError('expected job id and a Python command')
    root.mkdir(exist_ok=True)
    dst=root/(name+'.job')
    if any(root.glob(name+'.*')):
        raise FileExistsError(name)
    with tempfile.NamedTemporaryFile(dir=root,delete=False,suffix='.tmp') as f:
        f.write(json.dumps(args).encode('utf8'))
    tmp=Path(f.name)
    try:
        dst.hardlink_to(tmp)
    finally:
        tmp.unlink()
    return dst


if __name__=='__main__':
    print(submit(sys.argv[1],sys.argv[2:]))

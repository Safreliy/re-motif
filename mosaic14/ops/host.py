"""Inventory selected environment and code without probing unrelated drives."""
import sys
import json
import os
import platform
import hashlib
import shutil
import subprocess
import time
from pathlib import Path
from importlib.metadata import version

root = Path.cwd()
paths = [*root.glob('src/*.py'), *root.glob('src/bench/*.py'), *root.glob('ops/*.py'),
         *root.glob('ops/*.ps1'), *root.glob('ops/replica/*.py')]
data = {
    'epoch':time.time(), 'platform':platform.platform(), 'python':sys.version,
    'root':str(root),'dependencies':{key:version(key) for key in ['torch','numpy','pyarrow']},
    'gpu':subprocess.check_output([r'C:\Windows\System32\nvidia-smi.exe',
            '--query-gpu=name,memory.total,driver_version','--format=csv,noheader']).decode().strip(),
    'free':{disk:shutil.disk_usage(disk).free for disk in ['D:/','C:/']},
    'caches':{k:v for k,v in os.environ.items() if v.startswith(str(root)+'\\cache\\')},
    'source_sha256':{path.relative_to(root).as_posix():hashlib.sha256(path.read_bytes()).hexdigest()
                     for path in sorted(paths)}
}
with open('raw/host-'+str(int(data['epoch']))+'.json','x') as f:
    json.dump(data,f,indent=2)

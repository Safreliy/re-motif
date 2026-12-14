"""Replicate the two pre-existing reference results only, on the original public tasks."""
from pathlib import Path
import json, os, time, platform, hashlib
from unittest.mock import patch
import torch
import numpy as np
from ..neural_mosaic.runs_gpu import train, final


def atomic(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, allow_nan=False, indent=1))
    tmp.replace(path)


def main():
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    out = Path('base')
    out.mkdir()
    files = [Path(__file__), Path(train.__file__), Path(final.__file__),
             *Path(train.__file__).parents[1].glob('*.py')]
    atomic(out/'manifest.json', dict(pid=os.getpid(), python=platform.python_version(),
        torch=torch.__version__, numpy=np.__version__, cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(), started=time.time(),
        sha256={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in files}))
    print('PID', os.getpid(), flush=True)
    with patch.object(train,'build',final.build), patch.object(train,'dump',atomic):
        for s in range(2,7):
            tmp=out/f'temp{s}'
            tmp.mkdir()
            bank,init=train.run(tmp,'source',s,'B',16,'source',256)
            for method in ('transfer','half'):
                train.run(tmp,method,s,'B',16,'test',32,bank=bank,initial=init)
            tmp.replace(out/f'seed{s}')
    rows = [json.loads(line) for f in sorted(out.glob('seed*/metrics.jsonl'))
            for line in f.read_text().splitlines()]
    for method in ('transfer','half'):
        print(method,np.mean([r['nmse'] for r in rows if r['method']==method]))
    print('DONE',flush=True)


if __name__=='__main__':
    main()

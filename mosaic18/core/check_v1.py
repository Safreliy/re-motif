"""CPU-only reconstruction. Run python -B mosaic18/core/check_v1.py [train.bin]."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.v1 import train as early
import train as current


def reconstruct(path):
    torch.set_num_threads(1)
    sha = early.sha(path)
    if sha != '430a8e43a19dac958f6472abde8250623fdcfe7e7a357e5b8515bf787813a479':
        raise ValueError('train.bin differs from n05')
    data = torch.from_numpy(np.fromfile(path,'<u2').astype('int32'))
    result = dict(source='reconstructed_cpu_not_recorded_at_launch',seed=180701,
                  torch=torch.__version__,train_sha256=sha,versions={})
    reference = None
    for module in (early,current):
        record = dict(source_sha256=current.sha(Path(module.__file__)))
        result['versions'][module.__name__] = record
        stream = hashlib.sha256(f'{sha}:16:512'.encode())
        for i in range(1,8193):
            x,y = module.batch_at(data,i,16,512)
            start = ((i-1)*8192)%len(data)
            window = data[(torch.arange(8193)+start)%len(data)]
            if not torch.equal(x.flatten(),window[:-1]) or not torch.equal(y.flatten(),window[1:]):
                raise ValueError(f'bad step {i}')
            stream.update(x.numpy())
            stream.update(y.numpy())
            if i == 1024:
                prefix = stream.hexdigest()
        record['full_stream_sha256'] = stream.hexdigest()
        for variant in ('narrow','bank:matrix','bank:matrix_gate'):
            model = module.build_model(variant,180701)
            item = current.paired_hashes(model,data,16,512,sha)
            del model
            if item['stream_sha256'] != prefix or (reference and item != reference):
                raise ValueError((module,variant,item,reference))
            reference = record[variant] = item
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('path', type=Path, nargs='?', default=Path(r'D:\MosaicXV\extended\train.bin'))
    print(json.dumps(reconstruct(parser.parse_args().path),indent=2))

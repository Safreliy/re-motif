"""Independent CPU check of both trainers on a wrapping synthetic stream."""
import hashlib
import numpy as np
import torch

from mosaic18 import train
from core.v1 import train as early


def check():
    torch.set_num_threads(1)
    data = np.arange(19097, dtype=np.int32)
    a = torch.from_numpy(data)
    stream = hashlib.sha256(b'synthetic:16:512')
    for step in range(8192):
        span = data[np.arange(step*8192, (step+1)*8192+1) % len(data)]
        for module in (train, early):
            x, y = module.batch_at(a, step+1, 16, 512)
            if x.numpy().tobytes() != span[:-1].tobytes() or y.numpy().tobytes() != span[1:].tobytes():
                raise ValueError((module.__name__, step))
        if step < 1024:
            stream.update(span[:-1].tobytes()+span[1:].tobytes())
    ref = None
    for module in (early, train):
        for variant in ('narrow', 'bank:matrix', 'bank:matrix_gate'):
            model = module.build_model(variant, 180701)
            init = hashlib.sha256()
            n = 0
            for k, p in model.named_parameters():
                if k.split('.')[0] != 'ffn':
                    init.update(k.encode()+b'\x00'+p.detach().numpy().tobytes())
                    n += p.numel()
            if n != 54551552 or (ref is not None and init.hexdigest() != ref):
                raise ValueError((module.__name__, variant, n))
            ref = init.hexdigest()
            expected = dict(init_rest_sha256=ref, stream_sha256=stream.hexdigest())
            if train.paired_hashes(model, a, 16, 512, 'synthetic') != expected:
                raise ValueError('hash mismatch')
            print(module.__name__, variant, n, ref)
            del model


if __name__ == '__main__':
    check()

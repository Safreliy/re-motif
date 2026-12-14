import hashlib, json, tarfile, time
from pathlib import Path
import torch
import numpy as np

A100 = Path('../mosaic3-02c9c8d7/data/cifar-100-binary.tar.gz')
A10 = Path('../mosaic4-958a5278/cifar-10-binary.tar.gz')

def check():
    info = dict(utc=time.time(), torch=torch.__version__, device=torch.cuda.get_device_name(),
                memory=torch.cuda.mem_get_info())
    for path, prefix, digest in [
        (A100, 2, '58a81ae192c23a4be8b1804d68e518ed807d710a4eb253b1f2a199162a40d8ec'),
        (A10, 1, 'c4a38c50a1bc5f3a1c5537f2155ab9d68f9f25eb1ed8d9ddda3db29a59bca1dd')]:
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        assert actual == digest
        counts = dict(train=0, test=0)
        with tarfile.open(path) as archive:
            for m in archive:
                if not m.name.endswith('.bin'):
                    continue
                split = 'test' if 'test' in m.name else 'train'
                n, r = divmod(m.size, prefix + 3072)
                assert not r
                if split == 'train' and not counts[split]:
                    raw = archive.extractfile(m).read((prefix+3072)*256)
                    x = np.frombuffer(raw,np.uint8).reshape(256,-1)[:,prefix:].copy()
                    x = torch.tensor(x,device='cuda').reshape(-1,3,32,32).float()
                    info[path.name] = dict(sha256=actual, counts=counts, sample=list(x.shape),
                                           rgb=x.mean((0,2,3)).tolist())
                counts[split] += n
        assert counts == dict(train=50000,test=10000)
    return info

if __name__ == '__main__':
    print(json.dumps(check()))

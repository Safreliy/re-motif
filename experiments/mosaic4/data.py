"""Mosaic IV. Only train labels leave the binary reader prior to freeze."""
import hashlib
import tarfile
from pathlib import Path
import numpy as np

SHA = dict(c100="58a81ae192c23a4be8b1804d68e518ed807d710a4eb253b1f2a199162a40d8ec",
           c10="c4a38c50a1bc5f3a1c5537f2155ab9d68f9f25eb1ed8d9ddda3db29a59bca1dd")


def read(path, name):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA[name]:
        raise ValueError(f"{path}: invalid SHA-256")
    import io
    if name == "c100":
        train, test, skip = ["train.bin"], "test.bin", 2
    else:
        train, test, skip = [f"data_batch_{i}.bin" for i in range(1, 6)], "test_batch.bin", 1
    xs, ys = {}, {}
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r|gz") as tar:
        for item in tar:
            key = item.name.split("/")[-1]
            if key not in train and key != test:
                continue
            n = 50000 if key == "train.bin" else 10000
            rows = np.frombuffer(tar.extractfile(item).read(), dtype=np.uint8).reshape(n, 3072 + skip)
            xs[key] = rows[:, skip:].reshape(n, 3, 32, 32).copy()
            if key in train:
                ys[key] = rows[:, :skip].copy()
    return dict(train=np.concatenate([xs[key] for key in train]), test=xs[test]), np.concatenate([ys[key] for key in train])


def load(path100, path10):
    return {key: read(path, key)[0] for path, key in zip((path100, path10), SHA)}


def adapt_seed(task, seed, support):
    return 100000 * seed + 1000 * support + (20 if task == "c10all" else int(task[1:]))

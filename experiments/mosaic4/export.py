"""Export inference-only NM4 pairs. Loaded checkpoints must be trusted experiment files."""
import hashlib
from pathlib import Path

if __package__:
    from . import codec
else:
    import codec

RGB = dict(shape=(3,32,32), dtype="uint8", center=127.5, scale=127.5)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def pack4(q):
    """Two signed weights per byte. First weight in the least significant nibble."""
    import torch
    if q.dtype != torch.int8 or q.numel()%2 or q.min() < -8 or q.max() > 7:
        raise ValueError("Expected even number of int4 values")
    q = q.flatten().to(torch.uint8)
    return (q[0::2]&15) | (q[1::2]<<4)


def unpack4(buf, classes):
    import numpy as np
    if buf.dtype != np.uint8 or buf.shape != (1536*classes,):
        raise ValueError("Invalid int4 matrix")
    q = np.stack([buf&15, buf>>4], axis=1).reshape(3072, classes)
    return ((q^8).astype(np.int8)-8).astype(np.float32)


def encode(checkpoint, method, classes, *, local=False):
    """Weight sharing is permitted only for an identical frozen library.

    local=True charges task-specific definitions/weights in full for every task.
    """
    ids = list(map(int,classes))
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate class ID")
    task = dict(classes=ids)
    shared = None
    if "lib" in checkpoint:
        shared = dict(kind="dag1", input=RGB, lib=checkpoint["lib"], w=checkpoint["w"])
        task.update(map=checkpoint["map"], head=checkpoint["head"])
        if method == "free_weights" or local:
            task.update(shared)
            shared = None
        else:
            task["library"] = bytes.fromhex(sha(codec.pack(shared)))
    else:
        state = checkpoint.get("state_dict", checkpoint)
        task.update(input=RGB, kind=method)
        if method == "linear_q4":
            task.update(q4=pack4(state["q"]), scale=state["scale"], bias=state["bias"])
        elif method in ("cnn", "cnn_aug"):
            task["kind"] = "cnn"
            task.update(weights={k:v for k,v in state.items() if not k.endswith("num_batches_tracked")})
        elif method == "head_only":
            task.update(head=state["head"])
        else:
            raise ValueError(f"Unknown control {method}")
    return codec.pack(shared), codec.pack(task)


def decode(shared, task, *, numpy=True):
    payload = codec.unpack(task, numpy=numpy)
    if "library" in payload:
        if bytes.fromhex(sha(shared)) != payload.pop("library"):
            raise ValueError("Task file does not match library")
        common = codec.unpack(shared, numpy=numpy)
        if not common or set(common).intersection(payload):
            raise ValueError("Overlapping fields")
        payload.update(common)
    elif shared:
        raise ValueError("Unexpected library")
    if payload["input"] != RGB:
        raise ValueError("Unexpected preprocessing")
    if payload["kind"]=="iii48":
        if not numpy:
            raise ValueError("Decode native III with numpy=True")
        if __package__:
            from .export_iii import expand
        else:
            from export_iii import expand
        payload = expand(payload)
    if "qhead" in payload:
        if not numpy:
            raise ValueError("Decode quantized head using NumPy")
        if __package__:
            from .export_rate import dequantize
        else:
            from export_rate import dequantize
        payload["head"] = dequantize(payload.pop("qhead"))
    if numpy and "head" in payload:
        import numpy as np
        payload["head"] = payload["head"].astype(np.float32,copy=False)
    return payload


def save(folder, pair):
    """Content addressed storage. Full digest included in task files and counted."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, data in zip(("shared","task"), pair):
        if data:
            filename = sha(data)+".nm4"
            file = folder/filename
            if file.exists():
                if file.read_bytes() != data:
                    raise ValueError(f"Corrupt existing file {file}")
            else:
                file.write_bytes(data)
            paths[name] = filename
    return paths


def load(path, *, numpy=True):
    path = Path(path)
    task = path.read_bytes()
    if path.name != sha(task)+".nm4":
        raise ValueError("Invalid task digest or name")
    obj = codec.unpack(task, numpy=numpy)
    shared = (path.parent/(obj["library"].hex()+".nm4")).read_bytes() if "library" in obj else b""
    return decode(shared, task, numpy=numpy)


def read_pair(folder, paths):
    """Read task and shared files from a merged archive or an audit directory."""
    from zipfile import ZipFile
    folder = Path(folder)
    if (folder/"models.zip").exists():
        with ZipFile(folder/"models.zip") as archive:
            data = {k:archive.read("models/"+v) for k,v in paths.items()}
    else:
        data = {k:(folder/"models"/v).read_bytes() for k,v in paths.items()}
    for k,raw in data.items():
        if sha(raw)+".nm4" != paths[k]:
            raise ValueError(f"Corrupt archive entry {paths[k]}")
    return data.get("shared",b""),data["task"]

"""Read sealed local Olala tensor ranges without fetching or writing assets."""
import bisect
import hashlib
import json
from pathlib import Path

MODEL_BYTES = 13_579_677_592
HEADER_SHA = "81df2fdc92cc4faa6c66b9786d2103045c6b466a575b31f97151d64f653882f5"


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class Ranges:
    def __init__(self, path):
        self.path = Path(path)
        raw = (self.path / "header.bin").read_bytes()
        if hashlib.sha256(raw).hexdigest() != HEADER_SHA:
            raise ValueError("Unexpected Olala checkpoint header")
        self.base = len(raw)
        self.header = json.loads(raw[8:])
        self.ranges = sorted(
            tuple(map(int, file.stem.split("-")))
            for file in self.path.glob("[0-9]*-[0-9]*.json")
        )
        self.starts = [start for start, _ in self.ranges]
        self.verified = {}

    def get(self, name):
        import torch

        info = self.header[name]
        lo, hi = (self.base + offset for offset in info["data_offsets"])
        index = bisect.bisect_right(self.starts, lo) - 1
        if index < 0:
            raise FileNotFoundError(name)
        start, end = self.ranges[index]
        if hi > end:
            raise FileNotFoundError(f"No sealed range covers {name}")
        path = self.path / f"{start}-{end}.bin"
        if path not in self.verified:
            seal = json.loads(path.with_suffix(".json").read_bytes())
            if (seal["start"], seal["end"], path.stat().st_size) != (start, end, end - start):
                raise ValueError(f"Incorrect range geometry: {path}")
            if sha(path) != seal["sha256"]:
                raise ValueError(f"Range SHA mismatch: {path}")
            self.verified[path] = seal["sha256"]
        types = {"BF16": torch.bfloat16, "F32": torch.float32, "I64": torch.int64}
        dtype = types[info["dtype"]]
        mapped = torch.from_file(str(path), size=end - start, dtype=torch.uint8)
        return mapped[lo - start:hi - start].view(dtype).reshape(info["shape"])

    def expert_pair(self, layer):
        prefix = f"model.layers.{layer}.mlp.experts."
        return tuple(self.get(prefix + name + ".weight") for name in ("experts", "output_experts"))

"""Timing utilities and bounded GPU sampling. CUDA timings are wall times."""
import json
import os
from pathlib import Path
import subprocess
import threading
import time

import torch


def atomic(path, data):
    path = Path(path)
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False)+"\n", encoding="utf8")
    tmp.replace(path)


def stamp():
    torch.cuda.synchronize()
    return time.perf_counter()


@torch.inference_mode()
def measure(f, warm=10, count=40, blocks=5):
    for _ in range(warm):
        f()
    stamp()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    samples = []
    for _ in range(blocks):
        t = stamp()
        for _ in range(count):
            f()
        samples.append(1000*(stamp()-t)/count)
    return dict(ms=samples, calls=count, warm=warm,
                peak_bytes=torch.cuda.max_memory_allocated()-baseline)


class Monitor:
    def __init__(self, path, limit):
        self.path, self.limit = Path(path), limit
        self.stop = threading.Event()
        self.rows = []
        self.status = dict(pid=os.getpid(), start=time.time(), limit=limit,
                           torch=torch.__version__, gpu=torch.cuda.get_device_name(),
                           samples=self.rows)
        self.thread = threading.Thread(target=self.sample, daemon=True)

    def __enter__(self):
        atomic(self.path, self.status)
        self.thread.start()
        return self

    def sample(self):
        fields = "utilization.gpu,memory.used,power.draw,temperature.gpu"
        while not self.stop.is_set():
            try:
                s = subprocess.check_output(["nvidia-smi", "--query-gpu="+fields,
                    "--format=csv,noheader,nounits", "-i", "0"], timeout=5, text=True)
                self.rows.append([time.time(), *map(float, s.split(","))])
            except Exception as e:
                self.status["smi_error"] = str(e)
            atomic(self.path, self.status)
            self.stop.wait(3)

    def __exit__(self, exc, *_):
        self.stop.set()
        self.thread.join()
        self.status.update(end=time.time(), complete=exc is None)
        atomic(self.path, self.status)

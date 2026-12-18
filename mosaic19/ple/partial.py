"""Partial PLE GPU check using exclusively the first verified safetensors shard."""
import hashlib
import json
from pathlib import Path
from statistics import median
import time
import torch
from . import PLETable, encode, decode
from .probe import documents, ratio


class First(PLETable):
    shard_count = 12


def measure(f):
    for _ in range(3):
        f()
    torch.cuda.synchronize()
    times = []
    for _ in range(11):
        start = time.perf_counter()
        f()
        torch.cuda.synchronize()
        times.append((time.perf_counter()-start)*1000)
    return median(times)


@torch.inference_mode()
def main():
    from ..model19 import Store
    torch.set_num_threads(4)
    docs = documents()
    dev = torch.cat([ids for split,_,ids in docs if split=="dev"])
    ids = dev[dev<First.shard_count*First.shard_rows].contiguous()
    assert ids.numel() and ids.min()>=0
    gpu = ids.cuda()
    exact = First()
    truth = exact(gpu)
    # Independent lookup in each native tensor; no global BF16 expansion.
    with Store("model") as store:
        scale = store.get(First.prefix+"weight_scale")
        ref = torch.empty_like(truth,device="cpu")
        for i in range(First.shard_count):
            m = (ids//First.shard_rows)==i
            w = store.get(First.prefix+f"shard_{i}.weight")
            r = w.view(torch.uint8)[ids[m]%First.shard_rows]
            ref[m] = (r.view(torch.float8_e4m3fn).float()*scale.float()).bfloat16()
    assert torch.equal(ref,truth.cpu())
    result = dict(tokens=len(dev),all_ids=dev.numel(),partial_ids=len(ids),
                  unique=ids.unique().numel(),scale=scale.item(),identity=True,
                  sha256=hashlib.sha256(exact.raw_rows(ids).numpy().tobytes()).hexdigest(),
                  offload_ms=measure(lambda:exact(gpu)),modes={})
    for b in range(1,5):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        start = time.perf_counter()
        table = First(bits=b)
        torch.cuda.synchronize()
        elapsed = time.perf_counter()-start
        y = table(gpu)
        assert torch.equal(y,decode(*encode(truth,b),b))
        size = sum(x.nbytes for x in table.buffers())
        assert size == table.storage_bytes
        result["modes"][b] = dict(bytes=size,build_s=elapsed,ms=measure(lambda:table(gpu)),
                                  rel=ratio(y.float(),truth.float()),
                                  peak_alloc=torch.cuda.max_memory_allocated(),
                                  peak_reserved=torch.cuda.max_memory_reserved())
        del table,y
    path = Path("summaries/ple_partial.json")
    path.with_suffix(".tmp").write_text(json.dumps(result,allow_nan=False),encoding="utf-8")
    path.with_suffix(".tmp").replace(path)
    print(result)


if __name__ == "__main__":
    main()

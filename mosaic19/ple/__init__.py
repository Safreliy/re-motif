"""Qwen4 PLE row codecs. Store planes contiguously in little-endian order."""
import torch

WIDTH = 128
ROWS = 1250028 * 128


def payload(bits, rows=ROWS):
    if bits == 0:
        return rows * WIDTH + 2
    if bits not in (1, 2, 3, 4):
        raise ValueError(bits)
    return rows * (16 * bits + 2)


def encode(x, bits):
    """Symmetric midrise quantizer. Alternate integer assignments and LS scale."""
    if bits not in (1, 2, 3, 4) or x.shape[-1] != WIDTH:
        raise ValueError((bits, x.shape))
    x = x.float()
    if bits == 1:
        scale = x.abs().mean(-1, keepdim=True)
        codes = (x >= 0).byte()
    else:
        half = 1 << (bits - 1)
        step = x.square().mean(-1, keepdim=True).sqrt() * {2: .996, 3: .586, 4: .335}[bits]
        for _ in range(3):
            codes = (x / step.clamp_min(1e-30) + half).floor_().clamp_(0, 2*half-1)
            q = codes * 2 - (2*half-1)
            scale = (x*q).sum(-1, keepdim=True) / q.square().sum(-1, keepdim=True)
            step = scale * 2
        codes = codes.byte()
    shifts = torch.arange(8, dtype=torch.uint8, device=x.device)
    packed = torch.cat([((((codes >> i) & 1).unflatten(-1, (16,8))) << shifts)
                        .sum(-1, dtype=torch.uint8) for i in range(bits)], dim=-1)
    return packed, scale.bfloat16()


def decode(packed, scale, bits):
    shifts = torch.arange(8, dtype=torch.uint8, device=packed.device)
    planes = packed.unflatten(-1, (bits,16)).unsqueeze(-1)
    planes = ((planes >> shifts) & 1).flatten(-2)
    codes = planes[...,0,:]
    for i in range(1,bits):
        codes = codes + (planes[...,i,:] << i)
    return (codes.bfloat16() * 2 - ((1 << bits)-1)) * scale


def gather(packed, scale, ids, bits):
    return decode(packed[ids], scale[ids], bits)


class PLETable(torch.nn.Module):
    """Frozen embedding for Qwen4. Set device at construction, before inference."""
    prefix = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding."
    shard_rows = 1250028
    shard_count = 128

    def __init__(self, root="model", bits=0, device="cuda", chunk=16384):
        import json
        from pathlib import Path
        from safetensors import safe_open
        super().__init__()
        self.bits = bits
        self.register_buffer("weight", torch.empty(0, dtype=torch.bfloat16, device=device))
        root = Path(root)
        index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
        key = self.prefix + "weight_scale"
        with safe_open(root / index[key], framework="pt") as f:
            scale = f.get_tensor(key)
            if scale.dtype != torch.bfloat16 or scale.numel()!=1 or not 0 < scale.item() < float("inf"):
                raise ValueError("PLE weight_scale")
            self.multiplier = scale.item()
        rows = self.shard_count * self.shard_rows
        self.storage_bytes = payload(bits, rows)
        self.parts = []
        if bits:
            self.register_buffer("packed", torch.empty((rows,16*bits),device=device,dtype=torch.uint8))
            self.register_buffer("scale", torch.empty((rows,1),device=device,dtype=torch.bfloat16))
        for i in range(self.shard_count):
            key = self.prefix + f"shard_{i}.weight"
            import numpy as np
            path=root/index[key]
            with path.open("rb") as f:
                size=int.from_bytes(f.read(8),"little")
                assert 0<size<100000000
                info=json.loads(f.read(size))[key]
                lo,hi=info["data_offsets"]
                assert info["shape"]==[self.shard_rows,WIDTH] and info["dtype"]=="F8_E4M3"
                assert hi-lo==self.shard_rows*WIDTH
                arr=np.memmap(path,mode="c",dtype=np.uint8,offset=8+size+lo,shape=(self.shard_rows,WIDTH))
                tensor=torch.from_numpy(arr).view(torch.float8_e4m3fn)
                if tensor.dtype != torch.float8_e4m3fn or tensor.shape != (self.shard_rows, WIDTH):
                    raise ValueError(key)
                raw = tensor.view(torch.uint8)
                if not bits:
                    self.parts.append(raw)  # retain CPU file mappings
                    continue
                for start in range(0,self.shard_rows,chunk):
                    x = self.dequant(raw[start:start+chunk].to(device))
                    lo = i*self.shard_rows+start
                    sl = slice(lo,lo+len(x))
                    self.packed[sl], self.scale[sl] = encode(x,bits)

    def dequant(self, raw):
        return raw.view(torch.float8_e4m3fn).bfloat16() * self.multiplier

    def raw_rows(self, ids):
        """Return bytes of requested rows, preserving repeats and order."""
        flat = ids.reshape(-1).cpu()
        ordered, inv = flat.unique(sorted=True, return_inverse=True)
        part, counts = (ordered // self.shard_rows).unique_consecutive(return_counts=True)
        if len(part) and (part[0]<0 or part[-1]>=self.shard_count):
            raise IndexError("PLE row outside table")
        result = torch.empty((len(ordered),WIDTH),dtype=torch.uint8)
        start = 0
        for i,n in zip(part.tolist(),counts.tolist()):
            sl = slice(start,start+n)
            torch.index_select(self.parts[i],0,ordered[sl]-i*self.shard_rows,out=result[sl])
            start += n
        return result.index_select(0,inv).reshape(*ids.shape,WIDTH)

    def forward(self, ids):
        if self.bits:
            return gather(self.packed,self.scale,ids,self.bits)
        return self.dequant(self.raw_rows(ids).to(self.weight.device))

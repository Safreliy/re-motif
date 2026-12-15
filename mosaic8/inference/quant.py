"""FFN-only W8A8 and W4A16. No implicit fallback inside timed execution."""
import time
import torch
from torch import nn
from torch.nn import functional as F


def pack(weight, bits, group=128):
    w = weight.float()
    if bits == 8:
        scale = w.abs().amax(1, keepdim=True).clamp_min(1e-4) / 127
        return (w / scale).round().clamp(-127, 127).to(torch.int8), scale
    if bits != 4 or w.size(1) % group or group % 2:
        raise ValueError((bits, w.shape, group))
    x = w.view(w.size(0), -1, group)
    lo, hi = x.amin(-1), x.amax(-1)
    scale = (hi - lo).clamp_min(1e-4) / 15
    code = ((x - lo[..., None]) / scale[..., None]).round().clamp(0, 15).byte().view_as(w)
    zp = torch.stack((scale, lo + 8 * scale), dim=-1).transpose(0, 1).contiguous().to(weight.dtype)
    return (code[:, ::2] << 4) | code[:, 1::2], zp


def unpack(code, aux, bits, dtype):
    if bits == 8:
        return (code.float() * aux).to(dtype)
    q = torch.stack((code >> 4, code & 15), dim=-1).view(code.size(0), aux.size(0), -1)
    scale, zp = aux.transpose(0, 1).float().unbind(-1)
    return ((q.float()-8)*scale[..., None] + zp[..., None]).flatten(1).to(dtype)


def activation(x):
    scale = x.abs().amax(-1, keepdim=True).float().clamp_min_(1e-6) / 127
    q = (x / scale).round().clamp_(-127, 127).to(torch.int8)
    return q, scale


class QuantLinear(nn.Module):
    @classmethod
    def from_state(cls, state, prefix, bits, group):
        """Restore already-packed buffers without re-quantizing or unpacking."""
        module = cls.__new__(cls)
        nn.Module.__init__(module)
        module.bits, module.group = bits, group
        for key in ("aux", "bias", "weight"):
            module.register_buffer(key, state[prefix+key])
        return module

    def __init__(self, code, aux, bias, bits, group=128):
        super().__init__()
        self.bits = bits
        self.group = group
        self.register_buffer("aux", aux)
        self.register_buffer("bias", bias.detach())
        self.register_buffer("weight", code if bits == 8 else torch._convert_weight_to_int4pack(code, 8))

    def forward(self, x):
        a = x.reshape(-1, x.size(-1))
        if self.bits == 8:
            q, sx = activation(a)
            m = q.size(0)
            n = max(32, (m + 7) // 8 * 8)
            if m != n:
                q = F.pad(q, (0, 0, 0, n-m))
            y = torch._int_mm(q, self.weight.T)[:m]
            y = (y.float() * sx * self.aux.T + self.bias).to(x.dtype)
        else:
            y = torch._weight_int4pack_mm(a.contiguous(), self.weight, self.group, self.aux) + self.bias
        return y.view(*x.shape[:-1], -1)


@torch.no_grad()
def quantize(model, bits, native=True, group=128):
    """Replace 48 FFN projections in place. Unsupported kernels raise errors."""
    source_bytes = packed_bytes = 0
    elapsed = {"pack_s": 0., "convert_or_unpack_s": 0.}
    worst = 0.
    for i, block in enumerate(model.encoder.layer):
        for owner in (block.intermediate, block.output):
            dense = owner.dense
            w = dense.weight
            if w.is_cuda:
                torch.cuda.synchronize()
            start = time.perf_counter()
            code, aux = pack(w, bits, group)
            source_bytes += w.nbytes
            packed_bytes += code.nbytes + aux.nbytes
            if w.is_cuda:
                torch.cuda.synchronize()
            elapsed["pack_s"] += time.perf_counter()-start
            start = time.perf_counter()
            if native:
                mod = QuantLinear(code, aux, dense.bias, bits, group).eval()
                owner.dense = mod
            else:
                w.copy_(unpack(code, aux, bits, w.dtype))
            if w.is_cuda:
                torch.cuda.synchronize()
            elapsed["convert_or_unpack_s"] += time.perf_counter()-start
            if native and i == 0:
                # Probe both matrix directions including M < 16 and non-aligned M.
                for m in (7, 48, 97):
                    x = torch.randn(m, w.size(1), device=w.device, dtype=w.dtype)
                    y = mod(x)
                    if bits == 8:
                        q, sx = activation(x)
                        x = q.float() * sx
                    ref = F.linear(x.float(), unpack(code, aux, bits, torch.float32), dense.bias.float())
                    error = ((ref-y.float()).norm()/ref.norm().clamp_min(1e-7)).item()
                    if not error < .025:
                        raise RuntimeError(f"Unsafe INT{bits} kernel relative error {error}")
                    worst = max(worst, error)
    return dict(bits=bits, group=group if bits == 4 else "row",
                execution=("_int_mm" if bits == 8 else "_weight_int4pack_mm") if native else "expanded",
                kernel_probe_rel_error=worst if native else None,
                source_weight_bytes=source_bytes, packed_weight_and_aux_bytes=packed_bytes, **elapsed)

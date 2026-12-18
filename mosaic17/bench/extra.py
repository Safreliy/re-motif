"""Supplementary probes after the primary benchmark, kept in separate logs."""
import json
import sys
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from . import __main__ as benchmark


def dispatch(out):
    """Probe the actual first-layer q/k/v layouts with no concurrent benchmark."""
    from train import build_model
    model = build_model("bank:matrix_gate", benchmark.SEED).cuda()
    layer = model.layers[0]
    sdpa = F.scaled_dot_product_attention
    backends = [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION,
                SDPBackend.CUDNN_ATTENTION, SDPBackend.MATH]
    names = {int(b): b.name for b in backends}
    with Path(out).open("x", encoding="utf8") as f:
        for batch in (16, 1):
            tokens = torch.randint(4096, (batch, 513), generator=torch.Generator().manual_seed(benchmark.SEED))
            x = model.embed(tokens[:, :-1].cuda()).detach()
            for prec in ("bf16", "fp32"):
                for mode in ("train", "prefill", "decode"):
                    train = mode == "train"
                    with torch.set_grad_enabled(train), torch.autocast("cuda", enabled=prec=="bf16",
                                                                       dtype=torch.bfloat16):
                        past = None
                        start = 0
                        if mode == "decode":
                            start = 511
                            _, past = layer(x[:, :start], model.cos[:start], model.sin[:start], None)
                        with patch.object(F, "scaled_dot_product_attention", wraps=sdpa) as probe:
                            layer(x[:, start:], model.cos[start:], model.sin[start:], past)
                        q, k, v = (z.detach().requires_grad_(train) for z in probe.call_args.args)
                        causal = probe.call_args.kwargs["is_causal"]
                        row = dict(batch=batch, precision=prec, mode=mode, dtype=str(q.dtype),
                                   strides=[z.stride() for z in (q, k, v)], causal=causal)
                        try:
                            choice = torch.ops.aten._fused_sdp_choice.default(
                                q, k, v, None, 0., causal)
                            row["choice"] = names.get(choice, str(choice))
                        except (AttributeError, RuntimeError) as error:
                            row["choice_error"] = str(error)[:180]
                        for backend in backends:
                            try:
                                with sdpa_kernel(backend):
                                    y = sdpa(q, k, v, is_causal=causal)
                                    values = [y]
                                    if train:
                                        values.extend(torch.autograd.grad(y, (q, k, v), torch.ones_like(y)))
                                    row[backend.name] = "finite" if all(
                                        torch.isfinite(z).all().item() for z in values) else "nonfinite"
                                    del y, values
                            except (RuntimeError, NotImplementedError) as error:
                                row[backend.name] = str(error)[:180]
                        print(json.dumps(row), file=f, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "dispatch":
        dispatch(sys.argv[2])
    else:
        benchmark.PAIRS = [("stock+graph", "fusion+graph"),
                           ("views+graph", "fusion+graph")]
        benchmark.main()

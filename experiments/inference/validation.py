"""Measure logit and BPB deltas on a fixed prefix of cleaned WikiText validation."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from experiments.inference.check import autocast, load_model
from experiments.inference.shared8 import PackedShared8


VAL_SHA256 = "8ef749789ca0693435d20b3f81d5638c19edcebc5a68586dcf09bdf47ef9542f"
CONTEXT = 256
TARGETS = 32_768
BATCH = 8


@torch.inference_mode()
def measure(model, raw, device, precision):
    mode = "bf16" if precision == "bf16-autocast" else "fp32"
    weight_dtype = torch.bfloat16 if mode == "bf16" else model.tokens.weight.dtype
    variants = {
        "shared8": model,
        "packed_slots": PackedShared8(model, "slots", weight_dtype),
        "packed_grouped": PackedShared8(model, "grouped", weight_dtype),
        **{name: PackedShared8(model, compute_dtype=weight_dtype, approximation=name)
           for name in ("int8_weight", "drop_last", "linear_last")},
    }
    values = torch.frombuffer(bytearray(raw), dtype=torch.uint8).to(device=device, dtype=torch.long)
    counts = len(raw) - 1
    accumulators = {name: torch.zeros(4, device=device, dtype=torch.float64) for name in variants}
    ref_squared = torch.zeros((), device=device, dtype=torch.float64)
    for start in range(0, counts, BATCH * CONTEXT):
        chunk = values[start:start + BATCH * CONTEXT + 1]
        inputs = chunk[:-1].reshape(-1, CONTEXT)
        targets = chunk[1:]
        with autocast(device, mode):
            reference = model(inputs).flatten(0, 1).float()
            ref_squared += reference.square().sum(dtype=torch.float64)
            for name, candidate in variants.items():
                logits = reference if candidate is model else candidate(inputs).flatten(0, 1).float()
                delta = logits - reference
                acc = accumulators[name]
                acc[0] += F.cross_entropy(logits, targets, reduction="none").sum(dtype=torch.float64)
                acc[1] += delta.square().sum(dtype=torch.float64)
                acc[2] = torch.maximum(acc[2], delta.abs().max())
                acc[3] += (logits.argmax(dim=-1) == reference.argmax(dim=-1)).sum()
    ref_ce = accumulators["shared8"][0].item()
    ref_norm = max(ref_squared.item(), 1e-30)
    rows = {}
    for name, accumulator in accumulators.items():
        ce, squared, maximum, agreement = accumulator.tolist()
        rows[name] = {
            "bpb": ce / counts / math.log(2),
            "delta_bpb_vs_shared8": (ce - ref_ce) / counts / math.log(2),
            "max_abs_logit_delta": maximum,
            "rms_logit_delta": math.sqrt(squared / (counts * model.tokens.num_embeddings)),
            "relative_l2_logit_delta": math.sqrt(squared / ref_norm),
            "argmax_agreement": agreement / counts,
        }
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Prepared corpus directory containing val.bin")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--precision", choices=("fp32", "bf16", "bf16-autocast"), default="bf16-autocast")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    stream = (args.data / "val.bin").read_bytes()
    if sha256(stream).hexdigest() != VAL_SHA256:
        raise ValueError("val.bin differs from the archived cleaned WikiText validation")
    raw = stream[:TARGETS + 1]
    device = torch.device(args.device)
    torch.set_num_threads(args.threads)
    if device.type == "cuda":
        torch.backends.cuda.matmul.fp32_precision = "ieee"
    model = load_model(device, "fp32", seed=42, checkpoint=args.checkpoint)
    if args.precision == "bf16":
        model = model.to(dtype=torch.bfloat16)
    rows = measure(model, raw, device, args.precision)
    result = {
        "schema": 1, "torch": torch.__version__, "device": str(device), "precision": args.precision,
        "data": {"split": "validation", "stream_sha256": VAL_SHA256, "prefix_sha256": sha256(raw).hexdigest(),
                 "start_byte_offset": 0, "targets": TARGETS, "context": CONTEXT, "batch": BATCH},
        "checkpoint_sha256": sha256(args.checkpoint.read_bytes()).hexdigest(), "models": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

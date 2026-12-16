"""Run with python -m mosaic14.bench."""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import struct

import torch

from ..model import Config, Model
from .latency import benchmark, verify_cache


def _positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path, help="last.pt or its run directory")
    parser.add_argument("--data", required=True, type=Path, help="directory containing dev.bin")
    parser.add_argument("--out", required=True, type=Path, help="new result JSON path")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=("float32", "bfloat16", "float16"))
    parser.add_argument("--batch", type=_positive, default=1)
    parser.add_argument("--prompt", type=_positive, default=128)
    parser.add_argument("--decode", type=_positive, default=32)
    parser.add_argument("--warmup", type=_positive, default=5)
    parser.add_argument("--repeats", type=_positive, default=20)
    parser.add_argument("--token-offset", type=int, default=0, help="offset in uint16 tokens")
    parser.add_argument("--pack", action="store_true", help="replace FFN with its packed eval path")
    parser.add_argument("--atol", type=float)
    parser.add_argument("--rtol", type=float)
    return parser


def main(argv=None):
    parser = _parser()
    args = parser.parse_args(argv)
    device = torch.device(args.device)
    dtype_name = args.dtype or ("bfloat16" if device.type == "cuda" else "float32")
    dtype = getattr(torch, dtype_name)
    if args.token_offset < 0:
        parser.error("--token-offset must be nonnegative")
    if args.out.exists():
        parser.error("--out already exists")
    if not args.out.parent.is_dir():
        parser.error("--out parent directory must exist")
    ckpt = args.run / "last.pt" if args.run.is_dir() else args.run

    state = torch.load(ckpt, map_location="cpu", weights_only=True)
    config = state["config"]
    cfg = Config(**dict(config["model"], seed=config["seed"]))
    model = Model(cfg)
    model.load_state_dict(state["model"])
    del state
    model.eval().to(device=device, dtype=dtype)
    if args.prompt + args.decode > model.cos.size(0):
        parser.error("--prompt plus --decode exceeds model context")
    if args.pack and not hasattr(model.ffn, "pack"):
        parser.error("--pack requires a model FFN implementing pack()")

    count = args.batch * (args.prompt + args.decode)
    with (args.data / "dev.bin").open("rb") as file:
        file.seek(args.token_offset * 2)
        raw = file.read(count * 2)
    if len(raw) != count * 2:
        parser.error("dev.bin does not contain the requested window")
    token_ids = struct.unpack(f"<{count}H", raw)
    if max(token_ids) >= cfg.vocab:
        parser.error("dev.bin window contains token IDs outside the checkpoint vocabulary")
    tokens = torch.tensor(token_ids, device=device).reshape(args.batch, -1)
    prompt, continuation = tokens.split((args.prompt, args.decode), dim=1)
    defaults = {"float32": (5e-5, 5e-4), "float16": (5e-3, 1e-2), "bfloat16": (4e-2, 5e-2)}
    atol, rtol = defaults[dtype_name]
    atol = args.atol if args.atol is not None else atol
    rtol = args.rtol if args.rtol is not None else rtol

    with torch.inference_mode():
        packed_check = None
        if args.pack:
            expected = model(tokens)
            model.ffn = model.ffn.pack().eval()
            actual = model(tokens)
            torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
            packed_check = (actual.float() - expected.float()).abs().max().item()
            del actual, expected
        parity = verify_cache(model, prompt, continuation, atol=atol, rtol=rtol)
        if device.type == "cuda":
            torch.cuda.empty_cache()
        result = benchmark(model, prompt, continuation, warmup=args.warmup, repeats=args.repeats)

    with ckpt.open("rb") as file:
        checkpoint_digest = hashlib.file_digest(file, "sha256").hexdigest()
    result.update(
        schema=1, checkpoint=str(ckpt), checkpoint_sha256=checkpoint_digest,
        config=asdict(cfg), token_offset=args.token_offset,
        tokens_sha256=hashlib.sha256(raw).hexdigest(), dtype=dtype_name,
        packed=args.pack, packed_max_abs_error=packed_check, parity=parity,
        torch_version=str(torch.__version__), cuda_version=torch.version.cuda,
        gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        model_tensor_bytes=sum(t.nbytes for t in (*model.parameters(), *model.buffers())),
    )
    with args.out.open("x", encoding="utf-8") as output:
        json.dump(result, output, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()

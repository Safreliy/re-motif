"""Mosaic XXII worker. Stdout carries only UTF-8 NDJSON receipts."""
import argparse
from contextlib import redirect_stdout
import json
import os
from pathlib import Path
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from mosaic22.model.runtime import bound, load
from mosaic22.model.smoke import OpenSmoke


def send(row):
    print(json.dumps(row, ensure_ascii=False, allow_nan=False, default=str), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--xx", type=Path, default=Path("E:/MosaicXX"))
    parser.add_argument("--xix", type=Path, default=Path("E:/MosaicXIX"))
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--binding", type=Path, required=True)
    parser.add_argument("--binding-sha256", required=True)
    parser.add_argument("--arm", choices=("shared2001", "dp6"), required=True)
    parser.add_argument("--mode", choices=("smoke",), default="smoke")
    args = parser.parse_args()
    root, xx, xix = [p.resolve(strict=True) for p in (args.root, args.xx, args.xix)]
    files = [args.inputs.resolve(strict=True), args.binding.resolve(strict=True)]
    if not all(path.is_relative_to(root) for path in [Path.cwd().resolve(), *files]):
        raise ValueError("Work and new inputs must be in XXII")
    if len({root, xx, xix}) != 3 or not sys.flags.isolated or not sys.dont_write_bytecode:
        raise ValueError("Isolated -IB required and roots must differ")
    for flag in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        if os.environ.get(flag) != "1":
            raise ValueError("Offline flag required: " + flag)
    for name in ("TMP", "TEMP", "HF_HOME", "TORCH_HOME", "TRITON_CACHE_DIR", "CUDA_CACHE_PATH"):
        if not Path(os.environ[name]).resolve().is_relative_to(root):
            raise ValueError("Cache outside workspace: " + name)
    bound(files[1], args.binding_sha256)

    for stream in (sys.stdin, sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="strict")
    start = perf_counter()
    with redirect_stdout(sys.stderr):
        loaded = load(files[0], xx, xix, args.arm,
                      lambda event, **info: send({"event": event, **info}))
        handler = OpenSmoke(loaded, files[0], xx)
    send({"event": "ready", "binding_sha256": args.binding_sha256, "load_s": perf_counter() - start,
          "cases": handler.manifest()})
    for line in sys.stdin:
        case = json.loads(line)
        start = perf_counter()
        with redirect_stdout(sys.stderr):
            row = handler.run(case)
        row.update(case_id=case["case_id"], input_sha256=case["input_sha256"],
                   elapsed_s=perf_counter() - start)
        send(row)
        if row["token_match"] is False:
            return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

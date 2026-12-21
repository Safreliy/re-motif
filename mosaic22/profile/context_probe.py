"""One fixed-length frozen J30 context diagnostic with an independent timer."""
import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from mosaic22.model.runtime import bound, load, token_sha
from mosaic22.profile.worker import GpuSamples, Inference, publish


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "inputs", "binding", "fixture"):
        parser.add_argument("--" + name, required=True, type=Path)
    for name in ("binding-sha256", "fixture-sha256"):
        parser.add_argument("--" + name, required=True)
    opt = parser.parse_args()
    root = opt.root.resolve(strict=True)
    if not sys.flags.isolated or not sys.dont_write_bytecode or not all(
        path.resolve(strict=True).is_relative_to(root)
        for path in (opt.inputs, opt.binding, opt.fixture, Path.cwd())
    ):
        raise RuntimeError("Context diagnostic needs isolated XXII paths and -IB")
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="strict")
    binding = json.loads(bound(opt.binding, opt.binding_sha256).read_bytes())
    doc = json.loads(bound(opt.fixture, opt.fixture_sha256).read_bytes())
    with redirect_stdout(sys.stderr):
        loaded = load(opt.inputs, Path("E:/MosaicXX").resolve(), Path("E:/MosaicXIX").resolve(),
                      "shared2001", lambda *args, **kwargs: None)
        sampler = GpuSamples()
        decoder = Inference(loaded, sampler)
    publish({"event": "ready", "binding_sha256": opt.binding_sha256})
    try:
        for line in sys.stdin:
            case = json.loads(line)
            context = case["context"]
            if context != binding["context"] or context not in (2048, 8192):
                raise RuntimeError("Unbound context size")
            ids = doc["ids"][:context]
            digest = token_sha(ids)
            if (len(ids) != context or digest != doc["token_sha256"][str(context)]
                    or digest != case["input_sha256"]):
                raise RuntimeError("Open P01 input changed")
            started = time.perf_counter()
            with redirect_stdout(sys.stderr):
                # Warm kernels on the approved 256-token context, then start with a fresh KV.
                decoder.decode([ids[:256]], 4, baseline=True)
                warmup = time.perf_counter() - started
                row, generated = decoder.decode([ids], case["steps"], baseline=True)
            out = generated[0]
            publish({"case_id": case["case_id"], "input_sha256": digest,
                     "mode": "single J30 baseline diagnostic", "context": context,
                     "stop": "fixed", "tokens": len(out), "output_ids": out,
                     "output_token_sha256": token_sha(out), "elapsed_s": time.perf_counter() - started,
                     "warmup_context": 256, "warmup_s": warmup, "metrics": row})
    finally:
        sampler.close()


if __name__ == "__main__":
    main()

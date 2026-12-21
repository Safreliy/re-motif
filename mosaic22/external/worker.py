"""One guarded open E-Q4_0 intervention with exact wheel and tokens bound."""
import argparse
from contextlib import redirect_stdout
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from mosaic22.model.runtime import bound, load, rooted, token_sha
from mosaic22.model.worker import send


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "inputs", "binding", "wheel", "pilot", "pilot-dir", "dev"):
        parser.add_argument("--" + name, required=True, type=Path)
    for name in ("binding-sha256", "pilot-sha256", "dev-sha256", "case-id"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--xx", default="E:/MosaicXX", type=Path)
    parser.add_argument("--xix", default="E:/MosaicXIX", type=Path)
    args = parser.parse_args()
    for name, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, name, value.resolve(strict=True))
    caches = ["TEMP", "TMP", "HF_HOME", "TORCH_HOME", "TRITON_CACHE_DIR", "CUDA_CACHE_PATH"]
    owned = [args.inputs, args.binding, args.wheel, args.pilot, args.pilot_dir, args.dev, Path.cwd().resolve()]
    owned += [Path(os.environ[name]).resolve() for name in caches]
    offline = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")
    if (len({args.root, args.xx, args.xix}) != 3 or not all(p.is_relative_to(args.root) for p in owned)
            or not sys.flags.isolated or not sys.dont_write_bytecode
            or any(os.environ.get(flag) != "1" for flag in offline)):
        raise ValueError("Worker requires isolated XXII paths, offline flags and -IB")
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="strict")

    bound(args.binding, args.binding_sha256)
    pilot = json.loads(bound(args.pilot, args.pilot_sha256).read_bytes())
    dev = json.loads(bound(args.dev, args.dev_sha256).read_bytes())
    configuration = pilot["dataset"]
    sys.path.insert(0, str(bound(args.wheel, pilot["wheel"]["sha256"])))
    with redirect_stdout(sys.stderr):
        from mosaic22.draft import dev_inputs
        bound(Path(dev_inputs.__file__), configuration["train_source_sha256"])
        make = dev_inputs.make
        from mosaic22.external.codec import check_known_block, check_q5_0_block
        from mosaic22.external.partial import pilot as run
        from mosaic22.model.target import J30Target

        check_known_block()
        check_q5_0_block()
        model, head, tok, bench, *_ = load(args.inputs, args.xx, args.xix, "dp6",
                                          lambda event, **info: send({"event": event, **info}))
        target = J30Target(model, head, bench)
        from mosaic20.teacher.evaluate import examples

    max_tokens = configuration["context_tokens"]
    training = [tok.encode(make(family), add_special_tokens=False).ids[:max_tokens]
                for family in configuration["train_families"]]
    validation = {}
    open_dev = bound(rooted(args.xx, "data/dev.jsonl"), configuration["validation_sha256"])
    for row, tokens in examples(open_dev, tok, "dev", None):
        validation.setdefault(row["domain"], tokens[0, :max_tokens].tolist())
    evaluation = []
    for family in configuration["evaluation_sources"]:
        path = args.pilot_dir / (family + ".json")
        bound(path, dev["pilot"]["case_file_sha256"][family])
        ids = json.loads(path.read_bytes())["ids"][:max_tokens]
        if len(ids) != max_tokens or token_sha(ids) != configuration["evaluation_token_sha256"][family]:
            raise ValueError("Held-out evaluation prefix binding mismatch")
        evaluation.append(ids)
    ref = [token_sha(ids) for ids in [*training, *validation.values(), *evaluation]]
    combined = hashlib.sha256("".join(ref).encode("ascii")).hexdigest()
    send({"event": "ready", "binding_sha256": args.binding_sha256,
          "cases": [{"case_id": args.case_id, "input_sha256": args.pilot_sha256}]})
    for line in sys.stdin:
        case = json.loads(line)
        if (case["case_id"], case["input_sha256"]) != (args.case_id, args.pilot_sha256):
            raise ValueError("External intervention case binding")
        start = perf_counter()
        with redirect_stdout(sys.stderr):
            row = run(target, args.xix / "model", training, list(validation.values()), evaluation)
        row.update(stop="fixed", tokens=sum(len(ids) - 1 for ids in evaluation),
                   case_id=args.case_id, input_sha256=args.pilot_sha256, elapsed_s=perf_counter() - start,
                   token_sha256=args.pilot_sha256, output_token_sha256=combined, token_match=True,
                   evaluation_token_sha256=[token_sha(ids) for ids in evaluation],
                   bound_token_sha256=ref)
        send(row)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

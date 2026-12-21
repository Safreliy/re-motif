"""One-layer independent codec worker; one exact-token receipt per input."""
import argparse
from contextlib import redirect_stdout
import json
import os
from pathlib import Path
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from mosaic22.model.runtime import bound, load, read_rows, rooted, token_sha
from mosaic22.model.worker import send


def fixtures(small, lock, split):
    rows = {}
    for entry in lock["split"][split]:
        path = rooted(small, split + "/" + entry["id"] + ".json")
        d = json.loads(bound(path, entry["file_sha256"]).read_bytes())
        ids = d["ids"]
        if len(ids) != 64 or token_sha(ids) != entry["full_sha256"] or token_sha(ids[:8]) != entry["short_sha256"]:
            raise ValueError("External E-02 open tokens changed")
        rows[entry["id"]] = ids
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "inputs", "binding", "wheel", "open-lock", "source-dir", "cases"):
        parser.add_argument("--" + name, required=True, type=Path)
    for name in ("binding-sha256", "open-lock-sha256", "cases-sha256"):
        parser.add_argument("--" + name, required=True)
    for name in ("evaluation-lock", "evaluation-dir", "evaluation-proof"):
        parser.add_argument("--" + name, type=Path)
    for name in ("preparation-sha256", "evaluation-proof-sha256"):
        parser.add_argument("--" + name)
    parser.add_argument("--xx", default="E:/MosaicXX", type=Path)
    parser.add_argument("--xix", default="E:/MosaicXIX", type=Path)
    parser.add_argument("--layer", type=int, choices=(0, 20, 39), required=True)
    parser.add_argument("--tile", type=int, choices=(0, 16), default=0)
    args = parser.parse_args()
    for name, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, name, value.resolve(strict=True))
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="strict")
    cache_names = ("TEMP", "TMP", "HF_HOME", "TORCH_HOME", "TRITON_CACHE_DIR", "CUDA_CACHE_PATH")
    owned = [args.inputs, args.binding, args.wheel, args.open_lock, args.source_dir, args.cases,
             Path.cwd().resolve(), *(Path(os.environ[name]).resolve() for name in cache_names)]
    evaluation_paths = (args.evaluation_lock, args.evaluation_dir, args.evaluation_proof)
    evaluation_bindings = (*evaluation_paths, args.preparation_sha256, args.evaluation_proof_sha256)
    main_eval = any(evaluation_bindings)
    if main_eval and (not all(evaluation_bindings) or args.tile):
        raise ValueError("Held-out evaluation requires a complete M binding and full layer")
    if main_eval:
        owned.extend(evaluation_paths)
    if (len({args.root, args.xx, args.xix}) != 3 or not all(p.is_relative_to(args.root) for p in owned)
            or not sys.flags.isolated or not sys.dont_write_bytecode
            or any(os.environ.get(flag) != "1" for flag in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"))):
        raise ValueError("Isolated offline XXII environment required")
    bound(args.binding, args.binding_sha256)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    wheel_sha = "70bcd10edfe697fb2dad6e40af2234b9d8ece9a41a99761405121ebda1c3c1cd"
    sys.path.insert(0, str(bound(args.wheel, wheel_sha)))
    if main_eval:
        from mosaic22.external.e02_main import OPEN_SHA
        bound(args.open_lock, OPEN_SHA)
    lock = json.loads(bound(args.open_lock, args.open_lock_sha256).read_bytes())
    all_cases = json.loads(bound(args.cases, args.cases_sha256).read_bytes())
    train_fixture = fixtures(args.source_dir, lock, "train")
    pilot_fixture = fixtures(args.source_dir, lock, "pilot")
    scheduled = {row["case_id"]: row for row in all_cases}
    if not scheduled or len(scheduled) != len(all_cases):
        raise ValueError("Invalid E-02 case census")
    if main_eval:
        from mosaic22.external.e02_admission import preparation_digest
        from mosaic22.external.e02_main import EVAL_SHA, eval_ids, family_index, validate_proof

        proof = json.loads(bound(args.evaluation_proof, args.evaluation_proof_sha256).read_bytes())
        validate_proof(proof)
        if args.preparation_sha256 != proof["layer_preparation_sha256"][str(args.layer)]:
            raise ValueError("GPU preparation digest is not tied to the M release")
        evaluation = family_index(json.loads(bound(args.evaluation_lock, EVAL_SHA).read_bytes()))
        if args.evaluation_dir != args.evaluation_lock.parent or len(all_cases) != len(evaluation):
            raise ValueError("Held-out source directory or census differs from the release")
        for i, (case, record) in enumerate(zip(all_cases, evaluation.values(), strict=True)):
            if (case["family"], case["domain"], case["ordinal"], case["context"],
                    case["input_sha256"], case["open"]) != (
                    record["id"], record["domain"], i, 64, record["token_sha256"], False
            ) or not {"train_token_sha256", "validation_token_sha256", "repair_tensor_hashes"} <= case.keys():
                raise ValueError("Held-out cases differ from the ordered M release")

    with redirect_stdout(sys.stderr):
        import torch
        from mosaic22.draft import dev_inputs
        from mosaic22.external.codec import check_known_block, check_q5_0_block
        from mosaic22.external.full_layer import capture, encode_layer, score_case, train
        from mosaic22.model.target import J30Target

        check_known_block()
        check_q5_0_block()
        network, head, tok, bench, _, runtime_spec, _ = load(
            args.inputs, args.xx, args.xix, "dp6", lambda event, **info: send({"event": event, **info})
        )
        target = J30Target(network, head, bench)
        from mosaic19.model19 import Store
        from mosaic20.teacher.evaluate import examples

        path = bound(rooted(args.xx, "mosaic20/d/dp6_protected.json"),
                     "d417d27bf086a48e384d6bb2aa339b062bed1c42ca797832f31fc595ca3ec706")
        bit_plan = json.loads(path.read_bytes())[str(args.layer)]
        if len(bit_plan) != 256 or any(type(bits) is not int for bits in bit_plan):
            raise ValueError("Protected DP6 mask missing")
        pruned = [i for i, bits in enumerate(bit_plan) if not bits]
        bound(Path(dev_inputs.__file__), lock["synthetic_dev_module_sha256"])
        training = [tok.encode(dev_inputs.make(i), add_special_tokens=False).ids[:64]
                    for i in range(6)] + list(train_fixture.values())
        dev = bound(rooted(args.xx, "data/dev.jsonl"), lock["historical_dev_sha256"])
        validation = {}
        reference = runtime_spec["dev"]
        open_rows = read_rows(rooted(args.inputs, reference["file"]), reference["sha256"])
        checks = {row["id"]: row["token_sha256"] for row in open_rows}
        for record, ids in examples(dev, tok, "dev", None):
            if token_sha(ids[0].tolist()) != checks[record["id"]]:
                raise ValueError("Historical open validation token digest changed")
            validation.setdefault(record["domain"], ids[0, :64].tolist())
        validation = [validation[name] for name in ("python", "sql", "prose")]
        actual_train = [token_sha(x) for x in training]
        actual_val = [token_sha(x) for x in validation]
        for case in all_cases:
            if ("train_token_sha256" in case and case["train_token_sha256"] != actual_train
                    or "validation_token_sha256" in case and case["validation_token_sha256"] != actual_val):
                raise ValueError("Training/validation binding changed after predecessor")
        model_dir = args.xix / "model"
        preparation, caches = None, {}
        if not args.tile:
            torch.cuda.reset_peak_memory_stats()
            pre = perf_counter()
            traces = capture(target, [*training, *validation], (args.layer,))[args.layer]
            with Store(model_dir) as store:
                study, preparation = encode_layer(store, args.layer, traces, target.device, cache=caches)
            captured = perf_counter()
            counts = study.digests
            train_end = sum(map(len, training))
            val_end = train_end + sum(map(len, validation))
            deterministic_before = torch.are_deterministic_algorithms_enabled()
            torch.use_deterministic_algorithms(True)
            try:
                shared, shared_log = train(study, train_end, val_end, target.device, True)
                private, private_log = train(study, train_end, val_end, target.device, False)
            finally:
                torch.use_deterministic_algorithms(deterministic_before)
            recreated = {
                arm: {name: entry["sha256"] for name, entry in log["repair_tensors"].items()}
                for arm, log in (("shared", shared_log), ("private", private_log))
            }
            if any(case.get("repair_tensor_hashes", recreated) != recreated for case in all_cases):
                raise ValueError("Recreated train corrections differ from the approved short predecessor")
            preparation.update(capture_and_encode_s=captured - pre, training_s=perf_counter() - captured,
                               peak_cuda_allocated=torch.cuda.max_memory_allocated(),
                               peak_cuda_reserved=torch.cuda.max_memory_reserved(),
                               min_cuda_free_after_init=torch.cuda.mem_get_info()[0],
                               shared=shared_log, private=private_log, codec_data_sha256=counts,
                               train_token_sha256=actual_train, validation_token_sha256=actual_val)
            if main_eval and preparation_digest(preparation) != args.preparation_sha256:
                raise ValueError("Post-training preparation differs from the exact open pilot")
            del study, traces

    send({"event": "ready", "binding_sha256": args.binding_sha256,
          "cases": [{"case_id": c["case_id"], "input_sha256": c["input_sha256"]} for c in all_cases]})
    for line in sys.stdin:
        incoming = json.loads(line)
        case = scheduled[incoming["case_id"]]
        ids = (eval_ids(args.evaluation_dir, evaluation[case["family"]]) if main_eval
               else pilot_fixture[case["family"]][:case["context"]])
        digest = token_sha(ids)
        if digest != case["input_sha256"] or digest != incoming["input_sha256"]:
            raise ValueError("E-02 per-example input SHA")
        start = perf_counter()
        with redirect_stdout(sys.stderr):
            torch.cuda.reset_peak_memory_stats()
            if args.tile:
                traces = capture(target, [ids], (args.layer,))[args.layer]
                with Store(model_dir) as store:
                    _, row = encode_layer(store, args.layer, traces, target.device, experts=args.tile)
                row["linear_full_layer_encode_estimate_s"] = row["encode_and_active_forward_s"] * 256 / args.tile
            else:
                row = score_case(target, model_dir, args.layer, ids, case["ordinal"], caches, shared, private, pruned)
                row["preparation"] = preparation
            row.update(peak_cuda_allocated=torch.cuda.max_memory_allocated(),
                       peak_cuda_reserved=torch.cuda.max_memory_reserved(),
                       cuda_free_after_case=torch.cuda.mem_get_info()[0],
                       telemetry=bench.telemetry())
        send({**row, "case_id": case["case_id"], "input_sha256": digest, "token_sha256": digest,
              "output_token_sha256": token_sha(ids[1:]), "token_match": True,
              "stop": "pilot_cap" if case.get("pilot_cap") else "fixed",
              "tokens": len(ids)-1, "elapsed_s": perf_counter() - start})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

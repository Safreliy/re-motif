"""Bounded paired workers for native rollback, a small draft and fused routing."""
import argparse
from contextlib import nullcontext, redirect_stdout
import importlib.util
import json
import os
from pathlib import Path
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from mosaic22.model.runtime import bound, load, read_rows, rooted, token_sha
from mosaic22.model.worker import send


def secure_args():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "inputs", "binding", "cases", "dev"):
        parser.add_argument("--" + name, required=True, type=Path)
    for name in ("binding-sha256", "cases-sha256", "dev-sha256"):
        parser.add_argument("--" + name, required=True)
    for name in ("checkpoint", "nvrtc"):
        parser.add_argument("--" + name, type=Path)
    for name in ("checkpoint-sha256", "nvrtc-sha256", "cuda-source-sha256"):
        parser.add_argument("--" + name)
    parser.add_argument("--xx", default="E:/MosaicXX", type=Path)
    parser.add_argument("--xix", default="E:/MosaicXIX", type=Path)
    args = parser.parse_args()
    for name, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, name, value.resolve(strict=True))
    cache_names = ("TEMP", "TMP", "HF_HOME", "TORCH_HOME", "TRITON_CACHE_DIR", "CUDA_CACHE_PATH")
    owned = [args.inputs, args.binding, args.cases, args.dev, Path.cwd().resolve(),
             *(Path(os.environ[name]).resolve() for name in cache_names)]
    owned.extend(p for p in (args.checkpoint, args.nvrtc) if p is not None)
    if (len({args.root, args.xx, args.xix}) != 3 or not all(p.is_relative_to(args.root) for p in owned)
            or not sys.flags.isolated or not sys.dont_write_bytecode
            or any(os.environ.get(flag) != "1" for flag in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"))):
        raise ValueError("Isolated offline XXII environment required")
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="strict")
    return args


def open_dev(args, tokenizer, binding, spec):
    from mosaic20.teacher.evaluate import examples
    source = bound(rooted(args.xx, "data/dev.jsonl"), binding["dev_sha256"])
    reference = spec["dev"]
    data = read_rows(rooted(args.inputs, reference["file"]), reference["sha256"])
    hashes = {row["id"]: row["token_sha256"] for row in data}
    groups = {}
    for document, array in examples(source, tokenizer, "dev", None):
        ids = array[0].tolist()
        if token_sha(ids) != hashes[document["id"]]:
            raise ValueError("Historical open token hashes differ")
        groups.setdefault(document["domain"], []).append(ids)
    return groups


def main():
    args = secure_args()
    bound(args.binding, args.binding_sha256)
    dev = json.loads(bound(args.dev, args.dev_sha256).read_bytes())
    all_cases = json.loads(bound(args.cases, args.cases_sha256).read_bytes())
    scheduled = {case["case_id"]: case for case in all_cases}
    if not scheduled or len(scheduled) != len(all_cases):
        raise ValueError("Unbound or duplicate case")
    arms = {row["arm"] for row in all_cases}
    allowed = {"forced_native_reject", "native_boundary", "native_shared", "native_greedy", "tiny", "suffix",
               "fast_route", "fused", "fused_fast"}
    if not arms <= allowed:
        raise ValueError("Unsupported C/B arm")

    with redirect_stdout(sys.stderr):
        import torch
        from mosaic22.c_spec.native_verify import decode_recorded
        from mosaic22.draft.verify import decode, SuffixDraft
        from mosaic22.model.fast_route import install as install_fast
        from mosaic22.model.fused_experts import install as install_fusion
        from mosaic22.model.target import J30Target

        model, head, tok, bench, binding, spec, _ = load(
            args.inputs, args.xx, args.xix, "shared2001", lambda event, **info: send({"event": event, **info})
        )
        target = J30Target(model, head, bench)
        setup = {}
        if any(arm.startswith("native_") or arm == "forced_native_reject" for arm in arms):
            from transformers import cache_utils
            bound(Path(cache_utils.__file__),
                  "ecba41a19b244632e40e74569747deaa3128ea3ac16c1271dd07da6e0dfb6a2f")
            bound(Path(bench.hf.__file__),
                  "6e0bac4c340c90ece8ecfceb5e7ce461266c76c5ea762546377bbf83dee0d9ce")
        if "native_shared" in arms or "native_greedy" in arms:
            from mosaic22.draft.graph import ComposedDraft
            from mosaic22.draft.train import fit
            from mosaic22.draft import dev_inputs
            from mosaic22.c_spec.native_train import collect_greedy, shortlist_coverage

            bound(Path(dev_inputs.__file__), dev["generation"]["source_module_sha256"])
            params = dev["train"]
            def graph():
                torch.manual_seed(params["seeds"]["initialization"])
                return ComposedDraft(model, head, layers=tuple(params["bank_layers"]),
                                     width=params["connector_width"])

            if "native_shared" in arms:
                shared = graph()
                saved = torch.load(bound(args.checkpoint, args.checkpoint_sha256), map_location=target.device,
                                   weights_only=True)
                if saved["manifest_sha256"] != args.dev_sha256:
                    raise ValueError("Original D checkpoint has another train fingerprint")
                shared.load_state_dict(saved["parameters"])
                shared.frequent = saved["frequent"]
                shared.eval().requires_grad_(False)
                setup["native_shared"] = shared.inventory()
            if "native_greedy" in arms:
                time0 = perf_counter()
                groups = open_dev(args, tok, binding, spec)
                training = [tok.encode(dev_inputs.make(i), add_special_tokens=False).ids[:64]
                            for i in params["families"]]
                validation = [groups[name][0][:64] for name in ("python", "sql", "prose")]
                rows, counts, train_observed = collect_greedy(target, training)
                dev_rows, _, dev_observed = collect_greedy(target, validation)
                capture_s = perf_counter() - time0
                vocab = [token for token, _ in counts.most_common(128)]
                new = graph()
                checkpoint = fit(new, rows, dev_rows, counts, seed=params["seeds"]["sample_order"],
                                 checks=params["updates"])
                new.eval().requires_grad_(False)
                setup["native_greedy"] = {**new.inventory(), **checkpoint, "capture_s": capture_s,
                                         "train_s": perf_counter() - time0 - capture_s,
                                         "train_shortlist": shortlist_coverage(train_observed, vocab),
                                         "dev_shortlist": shortlist_coverage(dev_observed, vocab)}
        if "tiny" in arms:
            from mosaic22.c_spec.tiny import train_tiny
            groups = open_dev(args, tok, binding, spec)
            train = [seq[:128] for group in groups.values() for seq in group[:3]]
            val = [group[3][:128] for group in groups.values()]
            time0 = perf_counter()
            tiny, fit_stats = train_tiny(train, val)
            setup["tiny"] = {**tiny.inventory(), **fit_stats, "train_s": perf_counter() - time0}
        if arms & {"fused", "fused_fast"}:
            bound(args.nvrtc, args.nvrtc_sha256)
            bound(args.nvrtc.with_name("fused_qmv.cu"), args.cuda_source_sha256)
            module_spec = importlib.util.spec_from_file_location("mosaic22_nvrtc_qmv", args.nvrtc)
            nvrtc = importlib.util.module_from_spec(module_spec)
            module_spec.loader.exec_module(nvrtc)
            time0 = perf_counter()
            matvec = nvrtc.FusedMatvec()
            setup["jit_s"] = perf_counter() - time0

    send({"event": "ready", "binding_sha256": args.binding_sha256, "setup": setup,
          "cases": [{"case_id": c["case_id"], "input_sha256": c["input_sha256"]} for c in all_cases]})
    for line in sys.stdin:
        incoming = json.loads(line)
        case = scheduled[incoming["case_id"]]
        ids = case["input_ids"]
        digest = token_sha(ids)
        if digest != case["input_sha256"] or digest != incoming["input_sha256"]:
            raise ValueError("Case prompt token mismatch")
        start = perf_counter()
        eos = {248046, 248044} if case.get("real_eos") else set()
        steps, arm, k = case["steps"], case["arm"], case.get("k", 2)
        with torch.inference_mode(), redirect_stdout(sys.stderr):
            if case.get("warmup", True):
                decode(target, ids, 4, eos)
                if arm in {"fused", "fused_fast", "fast_route"}:
                    warmup_context = install_fast(model) if arm == "fast_route" else install_fusion(
                        model, matvec, fast_route=arm == "fused_fast"
                    )
                    with warmup_context:
                        decode(target, ids, 4, eos)
                elif arm in {"tiny", "suffix"}:
                    decode(target, ids, 4, eos, tiny if arm == "tiny" else SuffixDraft(), k)

            def measure(function, switch=nullcontext()):
                torch.cuda.reset_peak_memory_stats()
                telemetry = bench.telemetry()
                with switch:
                    row = function()
                return {**row, "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                        "gpu_free_bytes": torch.cuda.mem_get_info()[0], "telemetry_start": telemetry,
                        "telemetry_end": bench.telemetry()}

            def sequential():
                return decode(target, ids, steps, eos, timeout_s=case["timeout_s"])

            if arm in {"fused", "fused_fast", "fast_route"}:
                context = install_fast(model) if arm == "fast_route" else install_fusion(
                    model, matvec, fast_route=arm == "fused_fast"
                )
                if case.get("candidate_first", False):
                    result = measure(sequential, context)
                    reference = measure(sequential) if result["stop"] != "timeout" else result.copy()
                else:
                    reference = measure(sequential)
                    result = measure(sequential, context) if reference["stop"] != "timeout" else reference.copy()
            else:
                reference = measure(sequential)
            if arm not in {"fused", "fused_fast", "fast_route"} and reference["stop"] == "timeout":
                result = reference.copy()
            elif arm.startswith("native_") or arm == "forced_native_reject":
                if arm == "native_boundary":
                    from mosaic22.c_spec.boundary import check_boundary
                    trace = [check_boundary(target, ids, reference["output_ids"], count, eos) for count in (0, 1)]
                    native_sequences = [t["native_boundary_predictions"] + t["matching_continuation"] for t in trace]
                    clean_sequences = [t["reference_boundary_predictions"] + t["clean_continuation"] for t in trace]
                    result = {
                        "output_ids": [v for seq in native_sequences for v in seq],
                        "diagnostic_reference_ids": [v for seq in clean_sequences for v in seq],
                        "native_scenario_output_token_sha256": [token_sha(seq) for seq in native_sequences],
                        "reference_scenario_output_token_sha256": [token_sha(seq) for seq in clean_sequences],
                        "boundary_checks": trace, "boundary_diagnostic_only": True, "stop": "fixed",
                    }
                elif arm == "forced_native_reject":
                    if len(reference["output_ids"]) < 2:
                        raise ValueError("Need a reference token to force rejection")
                    wrong = (reference["output_ids"][1] + 1) % model.config.vocab_size

                    class Wrong:
                        def propose(self, frame, history, count, eos_ids):
                            return [wrong] * count

                    draft = Wrong()
                else:
                    draft = shared if arm == "native_shared" else new
                if arm != "native_boundary":
                    result = measure(lambda: decode_recorded(target, ids, steps, eos, draft, k, case["timeout_s"]))
            elif arm in {"suffix", "tiny"}:
                draft = SuffixDraft() if arm == "suffix" else tiny
                result = measure(lambda: decode(target, ids, steps, eos, draft, k, case["timeout_s"]))

        output_hash = token_sha(result["output_ids"])
        if result.get("boundary_diagnostic_only"):
            reference_output_hash = token_sha(result["diagnostic_reference_ids"])
            token_match = (
                output_hash == reference_output_hash
                and result["native_scenario_output_token_sha256"] == result["reference_scenario_output_token_sha256"]
                and all(check["token_match"] for check in result["boundary_checks"])
            )
        else:
            reference_output_hash = token_sha(reference["output_ids"])
            token_match = output_hash == reference_output_hash
        stop = result["stop"]
        if stop == "fixed" and eos:
            stop = "token_limit"
        terminal_id = result["output_ids"][-1] if stop == "eos" else None
        reference_terminal_id = reference["output_ids"][-1] if reference["stop"] == "eos" else None
        eos_verified = eos and terminal_id in eos and terminal_id == reference_terminal_id
        if eos and not result.get("boundary_diagnostic_only"):
            token_match = token_match and terminal_id == reference_terminal_id
        send({**result, "case_id": case["case_id"], "arm": arm, "input_sha256": digest,
              "reference": reference, "stop": stop, "tokens": len(result["output_ids"]),
              "token_match": token_match, "output_token_sha256": output_hash,
              "reference_output_token_sha256": reference_output_hash,
              "terminal_eos_id": terminal_id, "reference_terminal_eos_id": reference_terminal_id,
              "real_eos_verified": bool(eos_verified),
              "token_sha256": digest, "elapsed_s": perf_counter() - start, "setup": setup})
        if not token_match and stop != "timeout":
            return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

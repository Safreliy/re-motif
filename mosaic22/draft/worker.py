"""Isolated C/D worker using the open-profile assembly and queue protocol."""
import argparse
from contextlib import nullcontext, redirect_stdout
import json
import os
from pathlib import Path
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from mosaic22.model.runtime import bound, digest, load, rooted, token_sha
from mosaic22.model.worker import send


def run_cases(args):
    with redirect_stdout(sys.stderr):
        import torch
        from mosaic22.draft.dev_inputs import make
        from mosaic22.draft.graph import ComposedDraft
        from mosaic22.draft.train import collect, fit
        from mosaic22.draft.verify import decode, SuffixDraft, VerificationMismatch
        from mosaic22.model.target import J30Target
        from mosaic22.model.fast_route import install

        model, head, tok, bench, *_ = load(args.inputs, args.xx, args.xix, args.model_arm,
                                          lambda event, **info: send({"event": event, **info}))
        target = J30Target(model, head, bench)
        graphs = {}

    cases = json.loads(bound(args.cases, args.cases_sha256).read_bytes())
    if not isinstance(cases, list):
        raise ValueError("Expected an immutable case array")
    scheduled = {case["case_id"]: case for case in cases}
    if len(cases) != len(scheduled):
        raise ValueError("Duplicate case")
    send({"event": "ready", "binding_sha256": args.binding_sha256,
          "cases": [{"case_id": c["case_id"], "input_sha256": c["input_sha256"]} for c in cases]})
    for line in sys.stdin:
        incoming = json.loads(line)
        case = scheduled[incoming["case_id"]]
        if incoming["input_sha256"] != case["input_sha256"]:
            raise ValueError("Unbound case tokens")
        start = perf_counter()
        mode = case["mode"]
        if mode == "train":
            if case["input_sha256"] != args.dev_sha256:
                raise ValueError("Training manifest mismatch")
            with redirect_stdout(sys.stderr):
                def tokens(families):
                    return [tok.encode(make(f), add_special_tokens=False).ids for f in families]

                tr = args.dev["train"]
                sampled, counts = collect(target, tokens(tr["families"]), tr["sequence_cap"])
                from mosaic20.teacher.evaluate import examples
                validation = args.dev["validation"]
                file = bound(rooted(args.xx, validation["file"]), validation["source_sha256"])
                by_domain = {}
                for doc, ids in examples(file, tok, "dev", None):
                    by_domain.setdefault(doc["domain"], ids[0].tolist())
                valid, _ = collect(target, [by_domain[d] for d in ("python", "sql", "prose")],
                                   tr["sequence_cap"])
                trained = {}
                for control in case["controls"]:
                    torch.manual_seed(tr["seeds"]["initialization"])
                    graph = ComposedDraft(model, head, controls=control, layers=tuple(tr["bank_layers"]),
                                          width=tr["connector_width"])
                    metrics = fit(graph, sampled, valid, counts, seed=tr["seeds"]["sample_order"],
                                  checks=tr["updates"])
                    graph.eval().requires_grad_(False)
                    graphs[control] = graph
                    checkpoint = args.checkpoints / (control + ".pt")
                    temporary = checkpoint.with_suffix(".tmp")
                    torch.save({"parameters": graph.state_dict(), "frequent": graph.frequent,
                                "manifest_sha256": args.dev_sha256}, temporary)
                    os.replace(temporary, checkpoint)
                    trained[control] = {"checkpoint_sha256": digest(checkpoint), **metrics, **graph.inventory()}
            row = {"stop": "fixed", "tokens": sum(len(e[1]) for e in sampled), "token_match": True,
                   "token_sha256": args.dev_sha256, "output_token_sha256": args.dev_sha256,
                   "stage": "open_train", "trained": trained}
        else:
            if "pilot_id" in case:
                pilot = case["pilot_id"]
                file = bound(args.pilot / (pilot + ".json"),
                             args.dev["pilot"]["case_file_sha256"][pilot])
                ids = json.loads(file.read_bytes())["ids"][:case["context"]]
                if len(ids) != case["context"]:
                    raise ValueError("Invalid pilot context")
            else:
                ids = case["input_ids"]
            if case["input_sha256"] != token_sha(ids):
                raise ValueError("Bound prompt token mismatch")
            arm = case["arm"]
            if arm not in {"target", "suffix", "forced_reject", "fast_route", "oracle"} and arm not in graphs:
                checkpoint = args.checkpoints / (arm + ".pt")
                saved = torch.load(bound(checkpoint, case["checkpoint_sha256"]), map_location=target.device,
                                   weights_only=True)
                if saved["manifest_sha256"] != args.dev_sha256:
                    raise ValueError("Draft checkpoint development binding")
                config = args.dev["train"]
                graphs[arm] = ComposedDraft(model, head, controls=arm, layers=tuple(config["bank_layers"]),
                                            width=config["connector_width"])
                graphs[arm].load_state_dict(saved["parameters"])
                graphs[arm].frequent = saved["frequent"]
                graphs[arm].eval().requires_grad_(False)
            eos = {248046, 248044} if case.get("real_eos", False) else set()
            k = case.get("k", 1)
            try:
                with torch.inference_mode(), redirect_stdout(sys.stderr):
                    def measure(proposal, fast=False):
                        torch.cuda.reset_peak_memory_stats()
                        before = bench.telemetry()
                        with install(model) if fast else nullcontext():
                            result = decode(target, ids, case["steps"], eos, proposal, k, case["timeout_s"])
                        result.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                                      peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                                      gpu_free_bytes=torch.cuda.mem_get_info()[0],
                                      telemetry_start=before, telemetry_end=bench.telemetry())
                        return result

                    preliminary = perf_counter()
                    proposal = (None if arm in {"target", "forced_reject", "fast_route", "oracle"} else
                                SuffixDraft() if arm == "suffix" else graphs[arm])
                    if case.get("warmup", False):
                        decode(target, ids, 4, eos)
                        if proposal is not None:
                            decode(target, ids, 4, eos, proposal, k)
                        if arm == "fast_route":
                            with install(model):
                                decode(target, ids, 4, eos)
                    warmup_s = perf_counter() - preliminary
                    reference = measure(None) if mode == "paired_probe" else None
                    if arm == "target":
                        row = reference if reference is not None else measure(None)
                    elif reference is not None and reference["stop"] == "timeout":
                        row = reference
                    else:
                        if arm == "forced_reject":
                            if reference is None or len(reference["output_ids"]) < 2:
                                raise ValueError("Forced rejection requires a complete target reference")
                            wrong = (reference["output_ids"][1] + 1) % model.config.vocab_size

                            class Wrong:
                                def propose(self, frame, history, count, eos_ids):
                                    return [wrong] * count

                            proposal = Wrong()
                        if arm == "oracle":
                            if reference is None or reference["stop"] == "timeout":
                                raise ValueError("Oracle requires a complete sequential reference")

                            class Oracle:
                                def propose(self, frame, history, count, eos_ids):
                                    actual_next = len(history) - len(ids)
                                    return reference["output_ids"][actual_next:actual_next + count]

                            proposal = Oracle()
                        row = measure(proposal, fast=arm == "fast_route")
                        if arm == "oracle":
                            row["oracle_verification_only"] = True
                    row["warmup_s"] = warmup_s
            except VerificationMismatch as error:
                details = {"event": "greedy_verification_mismatch", "forward_predicted": error.predicted,
                           "rollback_replayed": error.replayed, "decode_offset": error.offset,
                           "retained_inputs": error.retained, "case_id": case["case_id"],
                           "input_sha256": case["input_sha256"], "token_match": False,
                           "stop": "token_mismatch", "tokens": error.offset, "elapsed_s": perf_counter() - start}
                send(details)
                return 2
            sha = token_sha(row["output_ids"])
            expected = (token_sha(reference["output_ids"]) if reference is not None
                        and reference["stop"] != "timeout" else case.get("reference_output_sha256"))
            if arm != "target" and not expected and row["stop"] != "timeout":
                raise ValueError("Speculative case has no frozen sequential output hash")
            row.update(token_match=expected is None or sha == expected,
                       token_sha256=case["input_sha256"], output_token_sha256=sha, tokens=len(row["output_ids"]))
            if reference is not None and row is not reference:
                row["reference"] = reference
                if not eos and row["decoded_tokens"] == reference["decoded_tokens"]:
                    row["phase_budget"] = {
                        "observed_decode_steps": row["decoded_tokens"],
                        "observed_decode_s": row["decode_s"] + reference["decode_s"],
                        "measured_ttft_s": row["ttft_s"] + reference["ttft_s"],
                        "warmup_s": row["warmup_s"],
                    }
            if eos:
                content = row["output_ids"][:-1] if row["stop"] == "eos" else row["output_ids"]
                row["text"] = tok.decode(content, skip_special_tokens=False)
            if row["stop"] == "fixed":
                if eos:
                    row["stop"] = "token_limit"
                elif case.get("pilot_cap", False):
                    row["stop"] = "pilot_cap"
        send({**row, "case_id": case["case_id"], "input_sha256": case["input_sha256"],
              "elapsed_s": perf_counter() - start})
        if not row["token_match"] and row["stop"] != "timeout":
            return 2
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--model-arm", choices=("shared2001", "dp6"), default="shared2001")
    parser.add_argument("--xx", default="E:/MosaicXX", type=Path)
    parser.add_argument("--xix", default="E:/MosaicXIX", type=Path)
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--binding", required=True, type=Path)
    parser.add_argument("--binding-sha256", required=True)
    parser.add_argument("--dev", required=True, type=Path)
    parser.add_argument("--dev-sha256", required=True)
    parser.add_argument("--cases", required=True, type=Path)
    parser.add_argument("--cases-sha256", required=True)
    parser.add_argument("--pilot", required=True, type=Path)
    parser.add_argument("--checkpoints", required=True, type=Path)
    args = parser.parse_args()
    for name in ("root", "xx", "xix", "inputs", "binding", "dev", "cases", "pilot", "checkpoints"):
        setattr(args, name, getattr(args, name).resolve(strict=True))
    caches = ["TEMP", "TMP", "HF_HOME", "TORCH_HOME", "TRITON_CACHE_DIR", "CUDA_CACHE_PATH"]
    owned = [args.inputs, args.binding, args.dev, args.cases, args.pilot, args.checkpoints, Path.cwd().resolve()]
    owned += [Path(os.environ[name]).resolve() for name in caches]
    offline = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")
    if (len({args.root, args.xx, args.xix}) != 3 or not all(p.is_relative_to(args.root) for p in owned)
            or not sys.flags.isolated or not sys.dont_write_bytecode
            or any(os.environ.get(flag) != "1" for flag in offline)):
        raise ValueError("Worker requires isolated XXII paths, offline flags and -IB")
    bound(args.binding, args.binding_sha256)
    args.dev = json.loads(bound(args.dev, args.dev_sha256).read_bytes())
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="strict")
    return run_cases(args)


if __name__ == "__main__":
    raise SystemExit(main())

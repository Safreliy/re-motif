"""Frozen open quality baselines with separate exact-ID prompt-tail NLL."""
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from mosaic22.c_spec.worker import secure_args
from mosaic22.draft.verify import decode
from mosaic22.model.runtime import bound, load, token_sha
from mosaic22.model.worker import send

EOS = {248046, 248044}
CAPS = {"sql": 128, "python": 64, "documents": 64}


def main():
    args = secure_args()
    bound(args.binding, args.binding_sha256)
    definition = json.loads(bound(args.dev, args.dev_sha256).read_bytes())
    all_cases = json.loads(bound(args.cases, args.cases_sha256).read_bytes())
    schedule = {row["case_id"]: row for row in all_cases}
    arm, = {row["model_arm"] for row in all_cases}
    if not schedule or len(schedule) != len(all_cases) or arm not in {"shared2001", "dp6"}:
        raise ValueError("Mixed or invalid open quality profile")
    for row in all_cases:
        ids = row["input_ids"]
        domain = row["domain"]
        if (row["input_sha256"] != token_sha(ids) or not ids or row["cap"] != CAPS[domain]
                or row["requests_sha256"] != definition["requests_sha256"]):
            raise ValueError("Unbound quality tokens or limits")

    with redirect_stdout(sys.stderr):
        import torch
        from torch.nn import functional as F
        from mosaic22.model.target import J30Target

        started = perf_counter()
        model, head, tok, bench, *_ = load(
            args.inputs, args.xx, args.xix, arm, lambda event, **info: send({"event": event, **info})
        )
        target = J30Target(model, head, bench)
        assembly_s = perf_counter() - started
        warmup = tok.encode("Write one word.", add_special_tokens=False).ids
        start = perf_counter()
        with torch.inference_mode():
            warmup_row = decode(target, warmup, 4, EOS, timeout_s=30)
            if warmup_row["stop"] == "timeout":
                raise RuntimeError("Open quality warmup timed out")
        warmup_s = perf_counter() - start
    send({"event": "ready", "binding_sha256": args.binding_sha256, "assembly_s": assembly_s,
          "warmup_s": warmup_s,
          "cases": [{"case_id": c["case_id"], "input_sha256": c["input_sha256"]} for c in all_cases]})
    for line in sys.stdin:
        incoming = json.loads(line)
        case = schedule[incoming["case_id"]]
        ids = case["input_ids"]
        digest = token_sha(ids)
        if incoming["input_sha256"] != digest or digest != case["input_sha256"]:
            raise ValueError("Worker input token digest differs from the open Q binding")
        timed = perf_counter()
        torch.cuda.reset_peak_memory_stats()
        with torch.inference_mode(), redirect_stdout(sys.stderr):
            start_telemetry = bench.telemetry()
            if case["mode"] == "nll":
                n = case["scored_tokens"]
                answer = case.get("answer_token_ids")
                if answer is None:
                    labels = ids[-n:]
                    sequence = ids
                    measurement = "prompt_tail_nll"
                else:
                    if any(token in EOS for token in answer):
                        raise ValueError("Reference answer fixture unexpectedly contains EOS")
                    labels = answer
                    sequence = [*ids, *answer]
                    if token_sha(sequence) != case["combined_sha256"]:
                        raise ValueError("Reference prompt and target combined token binding")
                    measurement = "fixed_reference_answer_nll"
                if not 0 < n < len(sequence) or len(labels) != n or token_sha(labels) != case["target_token_sha256"]:
                    raise ValueError("NLL target token binding")
                _, hidden = target.hidden(sequence, use_cache=False)
                logits = target.head(hidden[-n - 1:-1]).float()
                targets = torch.tensor(labels, dtype=torch.long, device=logits.device)
                nll = float(F.cross_entropy(logits, targets, reduction="sum"))
                row = {"stop": "fixed", "tokens": n, "nll_sum": nll,
                       "measurement": measurement, "target_token_sha256": token_sha(labels),
                       "output_token_sha256": token_sha(labels)}
            else:
                cap = 8 if case["mode"] == "short" else case["cap"]
                row = decode(target, ids, cap - 1, EOS, timeout_s=definition["generation"]["timeout_seconds"])
                output = row["output_ids"]
                stopped = row["stop"] == "eos"
                text = tok.decode(output[:-1] if stopped else output, skip_special_tokens=False)
                if row["stop"] == "fixed":
                    row["stop"] = "pilot_cap" if case["mode"] == "short" else "token_limit"
                row.update(text=text, tokens=len(output), terminal_eos_id=output[-1] if stopped else None,
                           measurement="open_quality_generation", output_token_sha256=token_sha(output),
                           model_elapsed_s=row["ttft_s"] + row["decode_s"])
            end_telemetry = bench.telemetry()
        row.update(case_id=case["case_id"], domain=case["domain"], model_arm=arm, case_mode=case["mode"],
                   input_sha256=digest, input_token_match=True, max_new_tokens=case["cap"],
                   elapsed_s=perf_counter() - timed, warmup_s=warmup_s,
                   assembly_s=assembly_s, telemetry_start=start_telemetry, telemetry_end=end_telemetry,
                   gpu_peak_allocated=torch.cuda.max_memory_allocated(),
                   gpu_peak_reserved=torch.cuda.max_memory_reserved())
        send(row)


if __name__ == "__main__":
    main()

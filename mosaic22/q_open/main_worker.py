"""One resident frozen baseline profile for released Q generation or reference NLL."""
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
from mosaic22.q_open.main_plan import CAPS, EOS, FAMILIES, verify_proof


def validate_jobs(jobs, args):
    arm, = {job["model_arm"] for job in jobs}
    domain, = {job["domain"] for job in jobs}
    phase, = {job["phase"] for job in jobs}
    expected = [f"sealed-{domain}-{i:02d}" for i in range(1, FAMILIES + 1)]
    if (arm not in {"shared2001", "dp6"} or phase not in {"generation", "reference_nll"}
            or [job["case_id"] for job in jobs] != expected):
        raise ValueError("Main Q schedule is not one frozen domain and baseline")
    is_nll = phase == "reference_nll"
    if is_nll:
        from mosaic22.q_open.main_plan import JOINT_SHA, LABELS_SHA, schedule
        release = json.loads(bound(args.checkpoint, args.checkpoint_sha256).read_bytes())
        if (release["decision"] != "GO" or release["package"] != "Q-reference-nll"
                or release["joint_sizing_sha256"] != JOINT_SHA or release["labels_sha256"] != LABELS_SHA
                or set(release["generation_terminal_sha256"]) != {f"{model}-{group}" for model, group in schedule()}):
            raise ValueError("Main Q NLL requires a separate post-generation release")
    elif args.checkpoint is not None or args.checkpoint_sha256 is not None:
        raise ValueError("Generation does not accept a reference token release")
    answer_keys = {"target_ids", "scored_tokens", "target_token_sha256", "combined_sha256"}
    for job in jobs:
        ids = job["input_ids"]
        if (job["open"] is not False or job["cap"] != CAPS[domain] or token_sha(ids) != job["input_sha256"]
                or not ids or job["mode"] != ("nll" if is_nll else "main")):
            raise ValueError("Main Q input or pane changed")
        if is_nll:
            answer = job["target_ids"]
            if (not answer or set(EOS).intersection(answer) or token_sha(answer) != job["target_token_sha256"]
                    or token_sha([*ids, *answer]) != job["combined_sha256"] or job["scored_tokens"] != len(answer)):
                raise ValueError("Main Q reference token binding differs")
        elif answer_keys & job.keys():
            raise ValueError("Generation package carries reference material")
    return arm, domain, phase


def main():
    args = secure_args()
    bound(args.binding, args.binding_sha256)
    proof = json.loads(bound(args.dev, args.dev_sha256).read_bytes())
    verify_proof(proof)
    jobs = json.loads(bound(args.cases, args.cases_sha256).read_bytes())
    arm, domain, phase = validate_jobs(jobs, args)
    pending = {job["case_id"]: job for job in jobs}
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
            warmup_row = decode(target, warmup, 4, set(EOS), timeout_s=30)
        if warmup_row["stop"] == "timeout":
            raise RuntimeError("Confirmed quality warmup timed out")
        warmup_s = perf_counter() - start
    send({"event": "ready", "binding_sha256": args.binding_sha256, "assembly_s": assembly_s, "warmup_s": warmup_s,
          "cases": [{"case_id": c["case_id"], "input_sha256": c["input_sha256"]} for c in jobs]})
    for line in sys.stdin:
        incoming = json.loads(line)
        case = pending.pop(incoming["case_id"])
        ids = case["input_ids"]
        digest = token_sha(ids)
        if incoming["input_sha256"] != digest or digest != case["input_sha256"]:
            raise ValueError("Unbound main quality request")
        started = perf_counter()
        torch.cuda.reset_peak_memory_stats()
        with torch.inference_mode(), redirect_stdout(sys.stderr):
            first = bench.telemetry()
            if phase == "reference_nll":
                labels = case["target_ids"]
                n = len(labels)
                _, hidden = target.hidden([*ids, *labels], use_cache=False)
                logits = target.head(hidden[-n - 1:-1]).float()
                targets = torch.tensor(labels, dtype=torch.long, device=logits.device)
                loss = float(F.cross_entropy(logits, targets, reduction="sum"))
                row = {"stop": "fixed", "tokens": n, "nll_sum": loss,
                       "measurement": "fixed_reference_answer_nll", "target_token_sha256": token_sha(labels),
                       "output_token_sha256": token_sha(labels), "combined_sha256": case["combined_sha256"]}
                case_mode = "nll"
            else:
                row = decode(target, ids, CAPS[domain] - 1, set(EOS), timeout_s=180)
                output = row["output_ids"]
                stopped = row["stop"] == "eos"
                row["stop"] = "token_limit" if row["stop"] == "fixed" else row["stop"]
                text = tok.decode(output[:-1] if stopped else output, skip_special_tokens=False)
                row.update(text=text, tokens=len(output), terminal_eos_id=output[-1] if stopped else None,
                           measurement="confirmed_quality_generation", output_token_sha256=token_sha(output),
                           model_elapsed_s=row["ttft_s"] + row["decode_s"])
                case_mode = "main"
            last = bench.telemetry()
        row.update(case_id=case["case_id"], domain=domain, model_arm=arm, case_mode=case_mode,
                   input_sha256=digest, input_token_match=True, max_new_tokens=CAPS[domain],
                   elapsed_s=perf_counter() - started, warmup_s=warmup_s, assembly_s=assembly_s,
                   telemetry_start=first, telemetry_end=last, gpu_peak_allocated=torch.cuda.max_memory_allocated(),
                   gpu_peak_reserved=torch.cuda.max_memory_reserved())
        send(row)


if __name__ == "__main__":
    main()

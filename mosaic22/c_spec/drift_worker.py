"""One bounded GPU diagnostic with deliberately nonmatching comparison arms."""
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from mosaic22.c_spec.worker import secure_args
from mosaic22.model.runtime import bound, load, token_sha
from mosaic22.model.worker import send


def main():
    args = secure_args()
    bound(args.binding, args.binding_sha256)
    bound(args.dev, args.dev_sha256)
    case, = json.loads(bound(args.cases, args.cases_sha256).read_bytes())
    prompt = case["input_ids"]
    if any((token_sha(ids) != case[field]) for ids, field in (
        (prompt, "input_sha256"), (case["frozen_output"], "frozen_output_token_sha256"),
        (case["frozen_suffix"], "frozen_suffix_token_sha256")
    )):
        raise ValueError("Unexpected drift fixture token digest")
    with redirect_stdout(sys.stderr):
        import torch
        from mosaic22.c_spec.drift import diagnose
        from mosaic22.draft.verify import decode
        from mosaic22.model.target import J30Target

        model, head, _, bench, *_ = load(
            args.inputs, args.xx, args.xix, "shared2001", lambda event, **info: send({"event": event, **info})
        )
        target = J30Target(model, head, bench)
    send({"event": "ready", "binding_sha256": args.binding_sha256,
          "cases": [{"case_id": case["case_id"], "input_sha256": case["input_sha256"]}]})
    request = json.loads(sys.stdin.readline())
    if (request["case_id"], request["input_sha256"]) != (case["case_id"], case["input_sha256"]):
        raise ValueError("Unbound drift request")
    start = perf_counter()
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode(), redirect_stdout(sys.stderr):
        phase = "warmup"
        latest = decode(target, prompt, 4, set(), timeout_s=30)
        if latest["stop"] == "fixed":
            phase = "baseline"
            baseline = latest = decode(target, prompt, 8, set(), timeout_s=30)
        if latest["stop"] == "fixed":
            phase = "baseline_repeat"
            repeated = latest = decode(target, prompt, 8, set(), timeout_s=30)
        if latest["stop"] == "fixed":
            phase = "suffix"
            report = diagnose(target, prompt, case["frozen_output"], baseline, case["frozen_suffix"],
                              case["frozen_accepted"])
    common = {"case_id": case["case_id"], "input_sha256": case["input_sha256"],
              "elapsed_s": perf_counter() - start}
    if latest["stop"] != "fixed":
        send({**common, "stop": "timeout", "tokens": len(latest["output_ids"]),
              "output_token_sha256": token_sha(latest["output_ids"]), "timeout_phase": phase})
        return
    if report["suffix_stop"] == "timeout":
        send({**common, **report, "stop": "timeout", "timeout_phase": "suffix",
              "tokens": len(report["suffix_output"]),
              "output_token_sha256": token_sha(report["suffix_output"])})
        return
    expected = case["frozen_output"]
    baseline_exact = baseline["output_ids"] == repeated["output_ids"] == expected
    report.update(
        case_id=case["case_id"], input_sha256=case["input_sha256"], tokens=len(baseline["output_ids"]),
        stop="fixed", output_token_sha256=token_sha(baseline["output_ids"]),
        token_match=(baseline_exact and report["suffix_output"] == expected and
                     all(arm["argmax_id"] == expected[8] for arm in report["forced_arms"].values())),
        baseline_repeatable=baseline_exact,
        baseline_repeat_ids=repeated["output_ids"], prior_case_sha256=case["prior_case_sha256"],
        matched_historical_suffix=report["suffix_output"] == case["frozen_suffix"],
        matched_historical_acceptance=report["suffix_accepted_lengths"] == case["frozen_accepted"]
            and report["suffix_proposal_lengths"] == case["frozen_proposed"],
        peak_allocated_bytes=torch.cuda.max_memory_allocated(), peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        elapsed_s=perf_counter() - start,
    )
    send(report)


if __name__ == "__main__":
    main()

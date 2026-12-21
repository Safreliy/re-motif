"""Generate a distinct B-02 open ABBA case after verified CUDA unpack micro."""
import argparse
import json
from pathlib import Path

from mosaic22.b_confirm.plan import ORDERS, eos_cases, fixed_cases
from mosaic22.b_confirm.preflight import check, compact
from mosaic22.b_unpack.worker import B_TIMING_SHA, KERNEL_SHA
from mosaic22.c_spec.drift_plan import sha, write
from mosaic22.external.e02_main import local_directory
from mosaic22.model.runtime import bound


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "profile", "proof", "protocol", "unpack-lock", "b-profile-lock", "micro-case", "micro-terminal"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--deploy-relative", required=True)
    parser.add_argument("--mode", choices=("fixed", "real_eos"), default="fixed")
    parser.add_argument("--stage", choices=("short", "pilot"), required=True)
    parser.add_argument("--context", type=int, choices=(256, 2048, 8192), default=256)
    parser.add_argument("--source-dir", type=Path)
    parser.add_argument("--q-open", type=Path)
    parser.add_argument("--prior-terminal", type=Path)
    parser.add_argument("--series-s", type=int, required=True)
    args = parser.parse_args()
    base = json.loads(bound(args.b_profile_lock, B_TIMING_SHA).read_bytes())
    proof_sha = sha(args.proof)
    profile_sha = sha(args.profile)
    lock_sha = sha(args.unpack_lock)
    micro_sha = sha(args.micro_case)
    micro_terminal = json.loads(args.micro_terminal.read_bytes())
    wrapped = json.loads(args.micro_case.read_bytes())
    micro = wrapped["row"]
    if (micro_terminal["status"] != "complete" or micro_terminal["stage"] != "bounded"
            or micro_terminal["package_id"] != "B-02-exact-unpack-micro"
            or micro_terminal["receipts"] != [micro_sha] or wrapped["plan_sha256"] != micro_terminal["plan_sha256"]
            or micro["stop"] != "fixed" or micro["numerical_pass"] is not True
            or micro["kernel_sha256"] != KERNEL_SHA or micro["input_sha256"] != lock_sha):
        raise ValueError("B-02 timing requires the exact successful bitwise CUDA precondition")
    getter = fixed_cases if args.mode == "fixed" else eos_cases
    source_rows, rule, steps = getter(args, base)
    required = base["fixed"]["steps"] + 1 if args.mode == "fixed" else rule["cap_total"]
    startup = base["fixed"]["startup_s"] if args.mode == "fixed" else rule["startup_s"]
    if args.series_s < startup + rule["case_timeout_s"]:
        raise ValueError("One complete bounded case with startup does not fit")
    profile_name = f"fixed-{args.context}" if args.mode == "fixed" else "eos"
    package = f"B-02-{profile_name}-{args.stage}"
    rows = []
    for i, (src, ids, digest) in enumerate(source_rows, 1):
        row = {"case_id": f"{package}/{src}", "source": src, "source_ordinal": i, "open": True,
               "order": ORDERS[(i - 1) % 2], "stage": args.stage, "test_mode": args.mode, "steps": steps,
               "input_ids": ids, "input_sha256": digest, "arm_timeout_s": rule["arm_timeout_s"],
               "case_timeout_s": rule["case_timeout_s"]}
        if args.mode == "real_eos":
            row["requests_sha256"] = rule["requests_sha256"]
        rows.append(row)
    prior = None
    if args.stage == "pilot":
        predecessor = f"B-02-{profile_name}-short"
        if args.prior_terminal is None:
            raise ValueError("Missing own B-02 short predecessor")
        receipt = json.loads(args.prior_terminal.read_bytes())
        if (receipt["package_id"], receipt["stage"], receipt["status"], receipt["profile_sha256"]) != (
            predecessor, "short", "complete", profile_sha
        ) or len(receipt["receipts"]) != 1:
            raise ValueError("Wrong B-02 short predecessor")
        evidence = []
        for i, digest in enumerate(receipt["receipts"]):
            observed = args.prior_terminal.parent / f"case-{i:05d}.json"
            decoded = json.loads(bound(observed, digest).read_bytes())
            if decoded["plan_sha256"] != receipt["plan_sha256"] or decoded["row"]["candidate"] != micro["candidate"]:
                raise ValueError("Wrong exact-unpack prior result")
            evidence.append(compact(decoded["row"]))
        budget = check(evidence, args.stage, required, rule["arm_timeout_s"], rule["case_timeout_s"])
        for row in rows:
            row.update(admission_evidence=evidence, admission_budget=budget)
        prior = {"terminal": f"queue/{predecessor}/terminal.json", "sha256": sha(args.prior_terminal)}
    deploy = local_directory(args.deploy_relative)
    prefix = f"E:/MosaicXXII/{deploy}"
    args.out.mkdir(parents=True, exist_ok=True)
    file = args.out / "cases.json"
    cases_sha = write(file, rows)
    manifest = {"stage": args.stage, "package_id": package, "phase_bind": "batch_decode_v1",
                "protocol": f"{deploy}/{args.protocol.name}", "protocol_sha256": sha(args.protocol),
                "profile_sha256": profile_sha, "proof": f"{deploy}/{args.proof.name}", "proof_sha256": proof_sha,
                "mode": "fixed" if args.mode == "fixed" else "generation",
                "required_tokens": required, "require_match": True, "timeout_s": rule["case_timeout_s"],
                "startup_s": startup, "series_s": args.series_s, "arm_timeout_s": rule["arm_timeout_s"],
                "planned_tasks": 3 if args.stage == "short" else len(rows), "tasks": rows,
                "command": ["D:/MosaicXI/env/Scripts/python.exe", "-IB", f"{prefix}/mosaic22/b_unpack/worker.py",
                            "--root", "E:/MosaicXXII", "--inputs", "E:/MosaicXXII/S-open-v3/open",
                            "--binding", f"{prefix}/{args.profile.name}", "--binding-sha256", profile_sha,
                            "--cases", f"{prefix}/{file.name}", "--cases-sha256", cases_sha,
                            "--dev", f"{prefix}/{args.unpack_lock.name}", "--dev-sha256", lock_sha,
                            "--checkpoint", f"{prefix}/micro-case.json", "--checkpoint-sha256", micro_sha]}
    if prior:
        manifest["prior"] = prior
    print(package, write(args.out / "manifest.json", manifest))


if __name__ == "__main__":
    main()

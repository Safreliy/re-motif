"""Generate one hashed short, pilot, or approved open B-only performance package."""
import argparse
import hashlib
import json
from pathlib import Path

from mosaic22.b_confirm.preflight import check, compact
from mosaic22.model.runtime import token_sha
from mosaic22.q_open.plan import write

ORDERS = (("target", "fused", "fused", "target"), ("fused", "target", "target", "fused"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fixed_cases(args, protocol):
    rule, = [r for r in protocol["fixed"]["profile"] if r["context"] == args.context]
    stage = args.stage
    if stage == "main":
        if (args.independent_lock is None or args.size_receipt is None or args.independent_lock_sha256 is None
                or args.size_sha256 is None or args.main_source_ordinal is None):
            raise ValueError("Main open B panel requires approved independent source and size receipts")
        if sha(args.independent_lock) != args.independent_lock_sha256 or sha(args.size_receipt) != args.size_sha256:
            raise ValueError("Independent source lock digest changed")
        lock = json.loads(args.independent_lock.read_bytes())
        size = json.loads(args.size_receipt.read_bytes())
        if (lock["id"] != "B-FUSED-INDEPENDENT-OPEN" or size["b_protocol_sha256"] != sha(args.b_protocol)
                or size["status"] != "eligible" or not 6 <= size["selected_sources"] <= 12):
            raise ValueError("Unbound or inadmissible B confirmation commitment")
        selected = lock["sources"][:size["selected_sources"]]
        expected = [f"B{i:02d}" for i in range(1, size["selected_sources"] + 1)]
        if [source["id"] for source in selected] != expected:
            raise ValueError("Independent source prefix is missing or out of order")
        if not 1 <= args.main_source_ordinal <= len(selected):
            raise ValueError("B source not in the committed prefix")
        selected = [selected[args.main_source_ordinal - 1]]
    else:
        selected = protocol["fixed"]["pilot_sources"][:1 if stage == "short" else 3]
    rows = []
    for source in selected:
        path = args.source_dir / (source["id"] + ".json")
        if sha(path) != source["file_sha256"]:
            raise ValueError("Open B source digest differs")
        input_ids = json.loads(path.read_bytes())["ids"][:args.context]
        digest = token_sha(input_ids)
        if len(input_ids) != args.context or digest != source["input_sha256"][str(args.context)]:
            raise ValueError("Open B token digest differs")
        rows.append((source["id"], input_ids, digest))
    steps = protocol["fixed"]["short_steps"] if stage == "short" else protocol["fixed"]["steps"]
    return rows, rule, steps


def eos_cases(args, protocol):
    rule = protocol["real_eos"]
    if args.stage == "main" or args.q_open is None or sha(args.q_open) != rule["requests_sha256"]:
        raise ValueError("Real EOS requires the separately bound open Q fixtures")
    raw = {row["case_id"]: row for line in args.q_open.read_bytes().splitlines() if line for row in [json.loads(line)]}
    selected = rule["source_ids"][:1 if args.stage == "short" else 3]
    rows = []
    for sid in selected:
        row = raw[sid]
        if token_sha(row["input_ids"]) != row["input_sha256"]:
            raise ValueError("Real EOS input digest differs")
        rows.append((sid, row["input_ids"], row["input_sha256"]))
    return rows, rule, (rule["short_total"] if args.stage == "short" else rule["cap_total"]) - 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "profile", "proof", "protocol", "b-protocol", "nvrtc"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--mode", choices=("fixed", "real_eos"), default="fixed")
    parser.add_argument("--stage", choices=("short", "pilot", "main"), required=True)
    parser.add_argument("--context", type=int, choices=(256, 2048, 8192), default=256)
    parser.add_argument("--source-dir", type=Path)
    parser.add_argument("--q-open", type=Path)
    parser.add_argument("--independent-lock", type=Path)
    parser.add_argument("--independent-lock-sha256")
    parser.add_argument("--size-receipt", type=Path)
    parser.add_argument("--size-sha256")
    parser.add_argument("--main-source-ordinal", type=int)
    parser.add_argument("--prior-terminal", type=Path)
    parser.add_argument("--series-s", type=int, required=True)
    args = parser.parse_args()
    protocol = json.loads(args.b_protocol.read_bytes())
    if (sha(args.protocol) != protocol["base_protocol_sha256"]
            or sha(args.nvrtc) != protocol["artifacts"]["nvrtc_sha256"]
            or sha(args.nvrtc.with_name("fused_qmv.cu")) != protocol["artifacts"]["cuda_source_sha256"]):
        raise ValueError("B source or queue protocol digest changed")
    root = "E:/MosaicXXII"
    stage = args.stage
    mode = args.mode
    profile = ("fixed-" + str(args.context)) if mode == "fixed" else "eos"
    package = "B-FUSED-CONF-01-" + profile
    name = f"{package}-{stage}"
    if mode == "fixed":
        if args.source_dir is None:
            raise ValueError("Fixed B source directory is required")
        records, rule, steps = fixed_cases(args, protocol)
        startup = protocol["fixed"]["startup_s"]
        required = protocol["fixed"]["steps"] + 1
    else:
        records, rule, steps = eos_cases(args, protocol)
        startup = rule["startup_s"]
        required = rule["cap_total"]
    cases = []
    offset = args.main_source_ordinal if stage == "main" else 1
    if stage == "main":
        name += f"-B{offset:02d}"
    for i, (source, ids, digest) in enumerate(records, offset):
        row = {"case_id": f"{name}/{source}", "source": source, "source_ordinal": i,
               "order": ORDERS[(i - 1) % 2], "stage": stage, "test_mode": mode, "open": True,
               "input_ids": ids, "input_sha256": digest, "steps": steps,
               "arm_timeout_s": rule["arm_timeout_s"], "case_timeout_s": rule["case_timeout_s"]}
        if mode == "real_eos":
            row["requests_sha256"] = rule["requests_sha256"]
        cases.append(row)

    args.out.mkdir(parents=True, exist_ok=True)
    case_file = args.out / (name + ".cases.json")
    cases_sha = "pending"

    def staged(path):
        return f"{root}/plans/{path.name}"

    cmd = ["D:/MosaicXI/env/Scripts/python.exe", "-IB", root + "/code/mosaic22/b_confirm/worker.py",
           "--root", root, "--inputs", root + "/inputs/open-smoke", "--binding", staged(args.profile),
           "--binding-sha256", sha(args.profile), "--cases", staged(case_file), "--cases-sha256", cases_sha,
           "--dev", staged(args.b_protocol), "--dev-sha256", sha(args.b_protocol),
           "--nvrtc", f"{root}/code/mosaic22/profile/{args.nvrtc.name}"]
    plan = {"stage": stage, "package_id": name, "phase_bind": "batch_decode_v1",
            "profile_sha256": sha(args.profile), "protocol": f"plans/{args.protocol.name}",
            "protocol_sha256": sha(args.protocol), "proof": f"plans/{args.proof.name}",
            "proof_sha256": sha(args.proof), "command": cmd, "tasks": cases, "require_match": True,
            "mode": "fixed" if mode == "fixed" else "generation", "timeout_s": rule["case_timeout_s"],
            "arm_timeout_s": rule["arm_timeout_s"],
            "startup_s": startup, "series_s": args.series_s, "required_tokens": required,
            "planned_tasks": 3 if stage == "short" else len(cases)}
    if args.series_s < startup + plan["timeout_s"]:
        raise ValueError("One complete bounded case with startup does not fit")
    if stage != "short":
        if args.prior_terminal is None:
            raise ValueError("Immutable predecessor receipt required")
        prior = json.loads(args.prior_terminal.read_bytes())
        predecessor_stage = "short" if stage == "pilot" else "pilot"
        predecessor_name = f"{package}-{predecessor_stage}"
        if (prior["package_id"], prior["stage"], prior["status"], prior["profile_sha256"]) != (
            predecessor_name, predecessor_stage, "complete", plan["profile_sha256"]
        ):
            raise ValueError("Incompatible predecessor")
        evidence = []
        for i, digest in enumerate(prior["receipts"]):
            observed = args.prior_terminal.parent / f"case-{i:05d}.json"
            if sha(observed) != digest:
                raise ValueError("B predecessor raw receipt fingerprint differs")
            evidence.append(compact(json.loads(observed.read_bytes())["row"]))
        budget = check(evidence, stage, required, rule["arm_timeout_s"], rule["case_timeout_s"])
        for case in cases:
            case["admission_evidence"] = evidence
            case["admission_budget"] = budget
        plan["prior"] = {"terminal": f"queue/{predecessor_name}/terminal.json", "sha256": sha(args.prior_terminal)}
    cases_sha = write(case_file, cases)
    cmd[cmd.index("--cases-sha256") + 1] = cases_sha
    print(name, write(args.out / f"{name}.json", plan))


if __name__ == "__main__":
    main()

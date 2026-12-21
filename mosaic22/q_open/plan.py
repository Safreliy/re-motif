"""Generate bounded open-quality manifests without storing raw prompts in Git."""
import argparse
import hashlib
import json
from pathlib import Path
from mosaic22.model.runtime import token_sha

CAPS = {"sql": 128, "python": 64, "documents": 64}
REQUESTS_SHA = "389dfc7eba0e3321e07f81bae84c9f2a3bc90927e6513ed833e0d9c164b8e86c"
ANSWER_FIXTURE_SHA = "4acd01b897ca507116d3656938921a9a12884ab36d41352450beb9b82ec703ec"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, obj):
    with path.open("x", encoding="utf-8", newline="\n") as out:
        json.dump(obj, out, ensure_ascii=False, indent=2)
        out.write("\n")
    return sha(path)


def read_jsonl(path):
    return [json.loads(line) for line in path.read_bytes().splitlines() if line]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "profile", "proof", "protocol", "quality-lock", "requests"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--stage", choices=("short", "pilot", "nll"), required=True)
    parser.add_argument("--domain", choices=CAPS, required=True)
    parser.add_argument("--model-arm", choices=("shared2001", "dp6"), required=True)
    parser.add_argument("--startup-s", type=int, required=True)
    parser.add_argument("--series-s", type=int, required=True)
    parser.add_argument("--planned-tasks", type=int, default=3)
    parser.add_argument("--prior-terminal", type=Path)
    parser.add_argument("--answer-tokens", type=Path)
    parser.add_argument("--answer-tokens-sha256")
    args = parser.parse_args()
    definition = json.loads(args.quality_lock.read_bytes())
    if (sha(args.requests) != REQUESTS_SHA or definition["requests_sha256"] != REQUESTS_SHA
            or definition["base_protocol_sha256"] != sha(args.protocol)):
        raise ValueError("Unexpected quality prompts or governing protocol digest")
    open_rows = sorted((r for r in read_jsonl(args.requests)
                        if r["case_id"].startswith(f"open-{args.domain}-")), key=lambda r: r["case_id"])
    if len(open_rows) != 3 or len({r["case_id"] for r in open_rows}) != 3:
        raise ValueError("Expected three bound sources per open quality domain")
    nll = args.stage == "nll"
    answer_rows = None
    if args.answer_tokens is not None:
        if not nll or args.answer_tokens_sha256 != ANSWER_FIXTURE_SHA or sha(args.answer_tokens) != ANSWER_FIXTURE_SHA:
            raise ValueError("Answer token fixture requires independent digest and NLL-only mode")
        answer_rows = {row["case_id"]: row for row in read_jsonl(args.answer_tokens)}
    if args.stage == "short":
        open_rows = open_rows[:1]
    cases = []
    for row in open_rows:
        ids = row["input_ids"]
        if token_sha(ids) != row["input_sha256"] or not ids:
            raise ValueError("Open quality case digest differs")
        case = {**row, "open": True, "mode": args.stage, "domain": args.domain,
                "model_arm": args.model_arm, "cap": CAPS[args.domain], "requests_sha256": REQUESTS_SHA}
        if nll:
            if answer_rows is not None:
                answer = answer_rows[row["case_id"]]
                labels = answer["target_ids"]
                if (not labels or answer["input_sha256"] != row["input_sha256"]
                        or token_sha(labels) != answer["target_sha256"]
                        or token_sha([*ids, *labels]) != answer["combined_sha256"]):
                    raise ValueError("Reference token digest differs")
                case["answer_token_ids"] = labels
                case["answer_tokens_sha256"] = args.answer_tokens_sha256
                case["combined_sha256"] = answer["combined_sha256"]
            else:
                if len(ids) <= 16:
                    raise ValueError("Prompt must have at least 17 tokens for matched NLL")
                labels = ids[-16:]
            case.update(scored_tokens=len(labels), target_token_sha256=token_sha(labels))
        cases.append(case)
    startup = args.startup_s
    timeout = definition["generation"]["timeout_seconds"]
    if startup <= 0 or args.series_s < startup + timeout:
        raise ValueError("Open quality profile has no case budget")
    root = "E:/MosaicXXII"
    arm = args.model_arm
    domain = args.domain
    stage = "bounded" if nll else args.stage
    label = ("nll-answer" if answer_rows else "nll-prompt") if nll else args.stage
    name = f"Q-open-{arm}-{domain}-{label}"
    args.out.mkdir(parents=True, exist_ok=True)
    case_file = args.out / (name + ".cases.json")
    cases_sha = write(case_file, cases)

    def staged(path):
        return f"{root}/plans/{path.name}"

    command = [
        "D:/MosaicXI/env/Scripts/python.exe", "-IB", root + "/code/mosaic22/q_open/worker.py",
        "--root", root, "--inputs", root + "/inputs/open-smoke", "--binding", staged(args.profile),
        "--binding-sha256", sha(args.profile), "--cases", staged(case_file), "--cases-sha256", cases_sha,
        "--dev", staged(args.quality_lock), "--dev-sha256", sha(args.quality_lock),
    ]
    plan = {"stage": stage, "package_id": name, "profile_sha256": sha(args.profile),
            "protocol": f"plans/{args.protocol.name}", "protocol_sha256": sha(args.protocol),
            "proof": f"plans/{args.proof.name}", "proof_sha256": sha(args.proof),
            "command": command, "tasks": cases, "mode": "fixed" if nll and not answer_rows else "generation",
            "require_match": False, "timeout_s": timeout, "startup_s": startup, "series_s": args.series_s,
            "required_tokens": max(row["scored_tokens"] for row in cases) if nll else CAPS[domain],
            "planned_tasks": args.planned_tasks}
    if args.stage == "pilot":
        if args.prior_terminal is None:
            raise ValueError("Full open panel requires one same-profile short receipt")
        prior = json.loads(args.prior_terminal.read_bytes())
        expected = f"Q-open-{arm}-{domain}-short"
        if (prior["package_id"], prior["stage"], prior["status"], prior["profile_sha256"]) != (
            expected, "short", "complete", plan["profile_sha256"]
        ):
            raise ValueError("Incompatible bounded predecessor")
        plan["prior"] = {"terminal": f"queue/{expected}/terminal.json", "sha256": sha(args.prior_terminal)}
    print(name, write(args.out / f"{name}.json", plan))


if __name__ == "__main__":
    main()

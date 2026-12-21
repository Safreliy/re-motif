"""Generate immutable E-02 tile, short or full open queue inputs."""
import argparse
import hashlib
import json
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, data):
    with path.open("x", encoding="utf-8", newline="\n") as out:
        json.dump(data, out, ensure_ascii=False, indent=2)
        out.write("\n")
    return sha(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "profile", "proof", "protocol", "open-lock"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--layer", type=int, choices=(0, 20, 39), required=True)
    parser.add_argument("--stage", choices=("tile", "short", "pilot"), required=True)
    parser.add_argument("--prior-terminal", type=Path)
    parser.add_argument("--startup-s", type=int, required=True)
    parser.add_argument("--series-s", type=int, required=True)
    parser.add_argument("--timeout-s", type=int, default=180)
    parser.add_argument("--planned-tasks", type=int, default=3)
    args = parser.parse_args()
    lock = json.loads(args.open_lock.read_bytes())
    package = f"E-02-L{args.layer}-{args.stage}"
    task_rows = lock["split"]["pilot"] if args.stage == "pilot" else lock["split"]["pilot"][:1]
    short = args.stage == "short"
    tasks = [
        {"case_id": f"{package}/{case['id']}", "family": case["id"], "open": True, "ordinal": index,
         "context": 8 if short else 64, "pilot_cap": short,
         "input_sha256": case["short_sha256"] if short else case["full_sha256"]}
        for index, case in enumerate(task_rows)
    ]
    root = "E:/MosaicXXII"

    def stage_path(path):
        return f"{root}/plans/{path.name}"

    plan = dict(package_id=package, mode="fixed", require_match=True, required_tokens=63,
                stage="bounded" if args.stage == "tile" else args.stage, planned_tasks=args.planned_tasks,
                startup_s=args.startup_s, timeout_s=args.timeout_s, series_s=args.series_s,
                protocol="plans/" + args.protocol.name, protocol_sha256=sha(args.protocol),
                profile_sha256=sha(args.profile), proof="plans/" + args.proof.name, proof_sha256=sha(args.proof),
                tasks=tasks)
    if args.stage == "pilot":
        if args.prior_terminal is None:
            raise ValueError("Full open pilot needs completed short prior")
        prior = json.loads(args.prior_terminal.read_bytes())
        expected = f"E-02-L{args.layer}-short"
        if (prior["package_id"], prior["stage"], prior["status"], prior["profile_sha256"]) != (
            expected, "short", "complete", plan["profile_sha256"]
        ):
            raise ValueError("Invalid E-02 short prior")
        predecessor = args.prior_terminal.parent / "case-00000.json"
        if sha(predecessor) != prior["receipts"][0]:
            raise ValueError("E-02 short case digest does not match its terminal")
        previous = json.loads(predecessor.read_bytes())["row"]["preparation"]
        for case in tasks:
            for field in ("train_token_sha256", "validation_token_sha256"):
                case[field] = previous[field]
            case["repair_tensor_hashes"] = {
                arm: {name: entry["sha256"] for name, entry in previous[arm]["repair_tensors"].items()}
                for arm in ("shared", "private")
            }
        plan["prior"] = {"terminal": f"queue/{expected}/terminal.json", "sha256": sha(args.prior_terminal)}
    if args.startup_s <= 0 or args.series_s < args.startup_s + args.timeout_s:
        raise ValueError("Insufficient bounded budget")
    args.out.mkdir(parents=True, exist_ok=True)
    file = args.out / (package + ".cases.json")
    cases_sha = write(file, tasks)
    plan["command"] = [
        "D:/MosaicXI/env/Scripts/python.exe", "-IB", root + "/code/mosaic22/external/e02_worker.py",
        "--root", root, "--binding", stage_path(args.profile), "--binding-sha256", sha(args.profile),
        "--inputs", root + "/inputs/open-smoke", "--wheel", root + "/deps/gguf-0.19.0-py3-none-any.whl",
        "--open-lock", stage_path(args.open_lock), "--open-lock-sha256", sha(args.open_lock),
        "--source-dir", root + "/inputs/e02public", "--cases", stage_path(file), "--cases-sha256", cases_sha,
        "--layer", str(args.layer), "--tile", "16" if args.stage == "tile" else "0",
    ]
    print(package, write(args.out / (package + ".json"), plan))


if __name__ == "__main__":
    main()

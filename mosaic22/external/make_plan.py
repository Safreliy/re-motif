"""Generate the single bounded E-LOCAL-01 operator plan."""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "profile", "proof", "protocol", "pilot", "dev"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--startup-s", type=int, required=True)
    parser.add_argument("--series-s", type=int, required=True)
    args = parser.parse_args()
    root = "E:/MosaicXXII"
    def rel(path):
        return "plans/" + path.name

    def absolute(path):
        return root + "/" + rel(path)

    def sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    if args.startup_s <= 0 or args.series_s < args.startup_s + 600:
        raise ValueError("Worker startup and complete case must both fit the bounded package")
    external = json.loads(args.pilot.read_bytes())
    timeout = external["case_timeout_seconds"]
    required = len(external["dataset"]["evaluation_sources"]) * (external["dataset"]["context_tokens"] - 1)
    command = [
        "D:/MosaicXI/env/Scripts/python.exe", "-IB", root + "/code/mosaic22/external/worker.py",
        "--root", root, "--inputs", root + "/inputs/open-smoke", "--binding", absolute(args.profile),
        "--binding-sha256", sha(args.profile), "--wheel", root + "/deps/" + external["wheel"]["name"],
        "--pilot", absolute(args.pilot), "--pilot-sha256", sha(args.pilot), "--pilot-dir", root + "/inputs/pilot",
        "--dev", absolute(args.dev), "--dev-sha256", sha(args.dev), "--case-id", "E/local01",
    ]
    plan = {
        "stage": "bounded", "package_id": "E-LOCAL-01", "profile_sha256": sha(args.profile),
        "protocol": rel(args.protocol), "protocol_sha256": sha(args.protocol),
        "proof": rel(args.proof), "proof_sha256": sha(args.proof), "mode": "fixed", "require_match": True,
        "startup_s": args.startup_s, "timeout_s": timeout, "series_s": args.series_s,
        "required_tokens": required, "planned_tasks": 1, "command": command,
        "tasks": [{"case_id": "E/local01", "input_sha256": sha(args.pilot), "open": True}],
    }
    with args.out.open("x", encoding="utf-8", newline="\n") as out:
        json.dump(plan, out, ensure_ascii=False, indent=2)
        out.write("\n")
    print(sha(args.out))


if __name__ == "__main__":
    main()

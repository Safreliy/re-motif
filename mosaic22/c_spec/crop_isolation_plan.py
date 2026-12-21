"""Build the single bounded crop-isolation case from the audited P01 file."""
import argparse
import json
from pathlib import Path

from mosaic22.c_spec.drift_plan import sha, write
from mosaic22.model.runtime import bound, token_sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "profile", "proof", "protocol", "diagnostic", "p01"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    spec = json.loads(args.diagnostic.read_bytes())
    bind = spec["input"]
    source = json.loads(bound(args.p01, bind["source_file_sha256"]).read_bytes())
    prompt = source["ids"][:bind["prefix_tokens"]]
    if source["id"] != bind["source"] or token_sha(prompt) != bind["input_sha256"]:
        raise ValueError("P01 changed")
    name = spec["id"]
    root = "E:/MosaicXXII"
    case = {"case_id": name + "/P01", "open": True, "input_ids": prompt,
            "input_sha256": bind["input_sha256"]}
    args.out.mkdir(parents=True, exist_ok=True)
    cases = args.out / (name + ".cases.json")
    cases_sha = write(cases, [case])

    def stage(path):
        return f"{root}/plans/{path.name}"

    limits = spec["resource_envelope"]
    command = [
        "D:/MosaicXI/env/Scripts/python.exe", "-IB", root + "/code/mosaic22/c_spec/crop_isolation_worker.py",
        "--root", root, "--inputs", root + "/inputs/open-smoke", "--binding", stage(args.profile),
        "--binding-sha256", sha(args.profile), "--cases", stage(cases), "--cases-sha256", cases_sha,
        "--dev", stage(args.diagnostic), "--dev-sha256", sha(args.diagnostic)
    ]
    plan = {"stage": "bounded", "package_id": name, "profile_sha256": sha(args.profile),
            "protocol": f"plans/{args.protocol.name}", "protocol_sha256": sha(args.protocol),
            "proof": f"plans/{args.proof.name}", "proof_sha256": sha(args.proof),
            "command": command, "tasks": [case], "mode": "fixed", "require_match": False,
            "timeout_s": limits["case_s"], "startup_s": limits["startup_s"], "series_s": limits["series_s"],
            "required_tokens": 20, "planned_tasks": 1}
    print(name, write(args.out / f"{name}.json", plan))


if __name__ == "__main__":
    main()

"""Create the single bounded queue plan from audited open prefixes."""
import argparse
import hashlib
import json
from pathlib import Path

from mosaic22.model.runtime import token_sha
from mosaic22.q_open.plan import write


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "profile", "proof", "protocol", "probe-lock", "source-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    lock = json.loads(args.probe_lock.read_bytes())
    inputs = []
    for source in lock["sources"]:
        path = args.source_dir / (source["id"] + ".json")
        if sha(path) != source["file_sha256"]:
            raise ValueError("Audited open file digest differs")
        case = json.loads(path.read_bytes())
        ids = case["ids"][:lock["tokens_per_input"]]
        if token_sha(ids) != source["token_sha256_64"]:
            raise ValueError("Audited fixed prefix digest differs")
        inputs.extend(ids)
    case = {"case_id": "A-FP8-L0-01/p01-p04", "open": True, "input_sha256": token_sha(inputs)}
    args.out.mkdir(parents=True, exist_ok=True)
    name = "A-FP8-L0-01"
    case_path = args.out / (name + ".case.json")
    case_sha = write(case_path, case)
    root = "E:/MosaicXXII"

    def stage(path):
        return f"{root}/plans/{path.name}"

    admission = lock["admission"]
    cmd = ["D:/MosaicXI/env/Scripts/python.exe", "-IB", root + "/code/mosaic22/a_fp8/worker.py",
           "--root", root, "--binding", stage(args.profile), "--binding-sha256", sha(args.profile),
           "--probe-lock", stage(args.probe_lock), "--probe-lock-sha256", sha(args.probe_lock),
           "--source-dir", root + "/inputs/pilot", "--case", stage(case_path), "--case-sha256", case_sha]
    plan = {"stage": "bounded", "package_id": name, "profile_sha256": sha(args.profile),
            "protocol": f"plans/{args.protocol.name}", "protocol_sha256": sha(args.protocol),
            "proof": f"plans/{args.proof.name}", "proof_sha256": sha(args.proof),
            "command": cmd, "tasks": [case], "mode": "fixed", "require_match": False,
            "timeout_s": admission["case_timeout_seconds"], "startup_s": admission["startup_seconds"],
            "series_s": admission["series_seconds"], "required_tokens": len(inputs), "planned_tasks": 1}
    print(name, write(args.out / f"{name}.json", plan))


if __name__ == "__main__":
    main()

"""Generate one isolated B-02 numeric probe manifest."""
import argparse
from pathlib import Path

from mosaic22.c_spec.drift_plan import sha, write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "profile", "proof", "protocol", "unpack-lock"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--deploy-relative", required=True)
    args = parser.parse_args()
    from mosaic22.external.e02_main import local_directory

    deploy = local_directory(args.deploy_relative)
    prefix = f"E:/MosaicXXII/{deploy}"
    name = "B-02-exact-unpack-micro"
    lock_sha = sha(args.unpack_lock)
    case = {"case_id": name + "/all-codes", "open": True, "kind": "unpack_micro", "input_sha256": lock_sha}
    args.out.mkdir(parents=True, exist_ok=True)
    cases = args.out / "cases.json"
    cases_sha = write(cases, [case])
    profile_sha = sha(args.profile)
    plan = {"stage": "bounded", "package_id": name, "profile_sha256": profile_sha,
            "proof": f"{deploy}/{args.proof.name}", "proof_sha256": sha(args.proof),
            "protocol": f"{deploy}/{args.protocol.name}", "protocol_sha256": sha(args.protocol),
            "command": ["D:/MosaicXI/env/Scripts/python.exe", "-IB", f"{prefix}/mosaic22/b_unpack/worker.py",
                        "--root", "E:/MosaicXXII", "--inputs", "E:/MosaicXXII/S-open-v3/open",
                        "--binding", f"{prefix}/{args.profile.name}", "--binding-sha256", profile_sha,
                        "--cases", f"{prefix}/{cases.name}", "--cases-sha256", cases_sha,
                        "--dev", f"{prefix}/{args.unpack_lock.name}", "--dev-sha256", lock_sha],
            "mode": "fixed", "require_match": False, "tasks": [case], "required_tokens": 1, "planned_tasks": 1,
            "timeout_s": 180, "startup_s": 120, "series_s": 330}
    print(name, write(args.out / "manifest.json", plan))


if __name__ == "__main__":
    main()

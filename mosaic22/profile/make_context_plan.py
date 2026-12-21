"""Seal the separately approved B1 context diagnostics at the original 120 s case cap."""
import argparse
import json
from pathlib import Path
import struct
import sys
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ops"))
from build_draft import OPS, ROOT
from build_smoke import CODE_COMMIT, PROTOCOL_COMMIT, as_json, git_blob, sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dest", "fixture", "b1-receipt", "smoke"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--context", choices=(2048, 8192), required=True, type=int)
    args = parser.parse_args()
    args.dest.mkdir(parents=True, exist_ok=True)
    base = f"A-CONTEXT-{args.context}"
    proto = "mosaic22/protocol.json"
    files = {proto: git_blob(PROTOCOL_COMMIT, proto), "fixture.json": args.fixture.read_bytes()}
    for name in ("runtime.py", "smoke.py", "worker.py"):
        path = f"mosaic22/model/{name}"
        files[path] = git_blob(CODE_COMMIT, path)
    for name in OPS:
        path = f"mosaic22/ops/{name}"
        files[path] = Path(path).read_bytes()
    for name in ("context_probe.py", "worker.py"):
        path = f"mosaic22/profile/{name}"
        files[path] = Path(path).read_bytes()
    baseline_raw = args.b1_receipt.read_bytes()
    baseline = json.loads(baseline_raw)["row"]
    if baseline["case_id"] != "A/256/b1" or not baseline["token_match"]:
        raise RuntimeError("Missing matched 256-context pilot for ETA")
    context = args.context
    source = json.loads(files["fixture.json"])
    packed = struct.pack(f"<{context}I", *source["ids"][:context])
    digest = sha(packed)
    if source["id"] != "P01" or digest != source["token_sha256"][str(context)]:
        raise RuntimeError("Context prefix binding changed")
    terms = baseline["metrics"]
    eta = {
        "scope": "Planning projection from the short B1/256 sample, not a measured TTFT at this context",
        "source_case_sha256": sha(baseline_raw),
        "ttft_s_scaled_linearly": max(row["ttft_s"] for row in terms) * context / 256,
        "max_p95_device_decode_step_s": max(
            row["p95_device_step_ms"] for row in terms
        ) / 1000,
        "warmup_s_reserved": baseline["warmup_s"],
        "decode_steps": 8,
        "case_timeout_s": 120,
    }
    eta["planning_s"] = 1.25 * (
        eta["ttft_s_scaled_linearly"] + 8 * eta["max_p95_device_decode_step_s"] + eta["warmup_s_reserved"]
    )
    files["proof.json"] = as_json(
        {"decision": "GO bounded diagnostics, conditional on concrete independent seal",
         "conductor_notice": 14093, "frozen_smoke_sha256": sha(args.smoke.read_bytes()), "eta": eta}
    )
    files["profile.json"] = as_json({
        "context": context, "setup": "B1, one timing after 256-context warmup, fresh KV",
        "fixture_sha256": sha(files["fixture.json"]),
        "files": {path: sha(raw) for path, raw in sorted(files.items())},
    })
    prefix = f"{ROOT}/{base}"
    files["manifest-bounded.json"] = as_json({
        "package_id": base + "-bounded", "stage": "bounded", "mode": "fixed", "require_match": False,
        "protocol": f"{base}/{proto}", "protocol_sha256": sha(files[proto]),
        "proof": f"{base}/proof.json", "proof_sha256": sha(files["proof.json"]),
        "profile_sha256": sha(files["profile.json"]), "timeout_s": 120, "startup_s": 120,
        "series_s": 600, "required_tokens": 9, "planned_tasks": 1,
        "tasks": [{"case_id": f"A/CONTEXT/{context}/P01", "context": context, "steps": 8,
                   "input_sha256": digest, "open": True}],
        "command": ["D:/MosaicXI/env/Scripts/python.exe", "-IB", "-u",
                    f"{prefix}/mosaic22/profile/context_probe.py", "--root", ROOT,
                    "--inputs", f"{ROOT}/S-open-v3/open", "--binding", f"{prefix}/profile.json",
                    "--binding-sha256", sha(files["profile.json"]), "--fixture", f"{prefix}/fixture.json",
                    "--fixture-sha256", sha(files["fixture.json"])],
    })
    for name in ("manifest-bounded.json", "proof.json", "profile.json"):
        (args.dest / name).write_bytes(files[name])
    receipt = {path: {"bytes": len(raw), "sha256": sha(raw)} for path, raw in sorted(files.items())}
    (args.dest / "build.json").write_bytes(as_json(receipt))
    package = args.dest / (base + ".zip")
    with zipfile.ZipFile(package, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path, raw in sorted(files.items()):
            item = zipfile.ZipInfo(path, date_time=(2026, 12, 21, 0, 0, 0))
            item.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(item, raw)
    print(package, sha(package.read_bytes()))
    print("build.json", sha((args.dest / "build.json").read_bytes()), "ETA", eta["planning_s"])


if __name__ == "__main__":
    main()

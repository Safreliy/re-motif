"""Build the bounded external-codec GPU package from independently pinned commits."""
import argparse
import json
from pathlib import Path
import zipfile

from build_smoke import PROTOCOL_SHA, as_json, git_blob, sha

BASE = "E-local-v1"
ROOT = "E:/MosaicXXII"
COMMIT = "8f1a453"
PILOT_SHA = "8d72ec1ffaa7c091341a918363cbd9694a088c716f778cebbb47116c02f18792"
WHEEL = "gguf-0.19.0-py3-none-any.whl"
WHEEL_SHA = "70bcd10edfe697fb2dad6e40af2234b9d8ece9a41a99761405121ebda1c3c1cd"
OPS = ("guard.py", "queue_runner.py", "process_job.py")
MODEL = ("runtime.py", "smoke.py", "worker.py", "target.py")
CODE = [f"mosaic22/model/{name}" for name in MODEL] + [
    "mosaic22/draft/dev.json", "mosaic22/draft/dev_inputs.py", "mosaic22/draft/verify.py",
    "mosaic22/external/pilot.json", "mosaic22/external/worker.py", "mosaic22/external/codec.py",
    "mosaic22/external/partial.py", "mosaic22/protocol.json",
]


def build(dest, smoke, proof_path, wheel, fixtures):
    loaded = {path: git_blob(COMMIT, path) for path in CODE}
    if sha(loaded["mosaic22/protocol.json"]) != PROTOCOL_SHA:
        raise RuntimeError("External protocol digest mismatch")
    if sha(loaded["mosaic22/external/pilot.json"]) != PILOT_SHA:
        raise RuntimeError("External pilot digest mismatch")
    loaded.update({f"mosaic22/ops/{path}": Path("mosaic22/ops", path).read_bytes() for path in OPS})
    loaded["audit.json"] = proof_path.read_bytes()
    proof = json.loads(loaded["audit.json"])
    if proof["decision"] != "GO" or proof["pilot_sha256"] != PILOT_SHA:
        raise RuntimeError("Unconfirmed E package")
    loaded["wheel/" + WHEEL] = wheel.read_bytes()
    if sha(loaded["wheel/" + WHEEL]) != WHEEL_SHA:
        raise RuntimeError("GGUF wheel digest mismatch")
    dev_path = "mosaic22/draft/dev.json"
    dev_sha = sha(loaded[dev_path])
    dev = json.loads(loaded[dev_path])
    for name in ("P04", "P05", "P06"):
        filename = f"{name}.json"
        data = (fixtures / filename).read_bytes()
        if sha(data) != dev["pilot"]["case_file_sha256"][name]:
            raise RuntimeError(f"Open source binding changed for {name}")
        loaded["sources/" + filename] = data
    profile_path = "profile.json"
    loaded[profile_path] = as_json(
        {"commit": COMMIT, "pilot_sha256": PILOT_SHA, "wheel_sha256": WHEEL_SHA,
         "smoke_evidence_sha256": sha(smoke.read_bytes()),
         "files": {name: sha(raw) for name, raw in sorted(loaded.items())}}
    )
    profile_sha = sha(loaded[profile_path])
    tag = "manifest-bounded.json"
    path_prefix = f"{ROOT}/{BASE}"
    loaded[tag] = as_json({
        "package_id": BASE + "-bounded", "stage": "bounded", "mode": "fixed",
        "protocol": f"{BASE}/mosaic22/protocol.json", "protocol_sha256": PROTOCOL_SHA,
        "proof": f"{BASE}/audit.json", "proof_sha256": sha(loaded["audit.json"]),
        "profile_sha256": profile_sha, "require_match": True, "timeout_s": 600,
        "startup_s": 240, "series_s": 1200, "required_tokens": 189, "planned_tasks": 1,
        "tasks": [{"case_id": "E/local01", "input_sha256": PILOT_SHA, "open": True}],
        "command": ["D:/MosaicXI/env/Scripts/python.exe", "-IB", "-u",
                    f"{path_prefix}/mosaic22/external/worker.py", "--root", ROOT,
                    "--inputs", f"{ROOT}/S-open-v3/open", "--binding", f"{path_prefix}/{profile_path}",
                    "--binding-sha256", profile_sha, "--wheel", f"{path_prefix}/wheel/{WHEEL}",
                    "--pilot", f"{path_prefix}/mosaic22/external/pilot.json", "--pilot-sha256", PILOT_SHA,
                    "--pilot-dir", f"{path_prefix}/sources", "--dev", f"{path_prefix}/{dev_path}",
                    "--dev-sha256", dev_sha, "--case-id", "E/local01"],
    })
    dest.mkdir(parents=True, exist_ok=True)
    receipt = {path: {"bytes": len(raw), "sha256": sha(raw)} for path, raw in loaded.items()}
    (dest / "build.json").write_bytes(as_json(receipt))
    package = dest / (BASE + ".zip")
    with zipfile.ZipFile(package, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path, raw in sorted(loaded.items()):
            item = zipfile.ZipInfo(path, date_time=(2026, 12, 21, 0, 0, 0))
            item.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(item, raw)
    print(package, sha(package.read_bytes()))
    print(tag, receipt[tag]["sha256"], "build.json", sha((dest / "build.json").read_bytes()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dest", "smoke", "proof", "wheel", "fixtures"):
        parser.add_argument("--" + name, required=True, type=Path)
    opt = parser.parse_args()
    build(opt.dest, opt.smoke, opt.proof, opt.wheel, opt.fixtures)


if __name__ == "__main__":
    main()

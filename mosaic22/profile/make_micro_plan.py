"""Seal the bounded B NVRTC microbench using the audited J30 loader."""
import argparse
import json
from pathlib import Path
import sys
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ops"))
from build_draft import COMMIT, OPS, ROOT
from build_smoke import as_json, git_blob, sha

BASE = "B-MICRO-QMV-01"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dest", "fixture", "smoke", "proof"):
        parser.add_argument("--" + name, required=True, type=Path)
    opt = parser.parse_args()
    opt.dest.mkdir(parents=True, exist_ok=True)
    protoname = "mosaic22/protocol.json"
    files = {protoname: git_blob(COMMIT, protoname), "proof.json": opt.proof.read_bytes(),
             "fixture.json": opt.fixture.read_bytes()}
    for path in OPS:
        path = f"mosaic22/ops/{path}"
        files[path] = Path(path).read_bytes()
    for path in ("mosaic22/model/runtime.py", "mosaic22/model/target.py", "mosaic22/draft/verify.py"):
        files[path] = git_blob(COMMIT, path)
    for name in ("fused_qmv.cu", "nvrtc_qmv.py", "micro_qmv.py"):
        path = f"mosaic22/profile/{name}"
        files[path] = Path(path).read_bytes()
    prefix = f"{ROOT}/{BASE}"
    fixture = json.loads(files["fixture.json"])
    if fixture["id"] != "P01":
        raise RuntimeError("B microbench requires the bound P01 open prefix")
    files["profile.json"] = as_json(
        {"scope": "256 context, one routed step on frozen J30; layers 0/20/39",
         "frozen_smoke_sha256": sha(opt.smoke.read_bytes()),
         "files": {path: sha(raw) for path, raw in sorted(files.items())}}
    )
    files["manifest-bounded.json"] = as_json({
        "package_id": BASE + "-bounded", "stage": "bounded", "mode": "fixed",
        "protocol": f"{BASE}/{protoname}", "protocol_sha256": sha(files[protoname]),
        "proof": f"{BASE}/proof.json", "proof_sha256": sha(files["proof.json"]),
        "profile_sha256": sha(files["profile.json"]), "require_match": False, "timeout_s": 90,
        "startup_s": 150, "series_s": 600, "required_tokens": 256, "planned_tasks": 1,
        "tasks": [{"case_id": "B/qmv-P01", "input_sha256": fixture["token_sha256"]["256"], "open": True}],
        "command": ["D:/MosaicXI/env/Scripts/python.exe", "-IB", "-u",
                    f"{prefix}/mosaic22/profile/micro_qmv.py", "--root", ROOT,
                    "--inputs", f"{ROOT}/S-open-v3/open", "--binding", f"{prefix}/profile.json",
                    "--binding-sha256", sha(files["profile.json"]), "--fixture", f"{prefix}/fixture.json",
                    "--fixture-sha256", sha(files["fixture.json"])],
    })
    for name in ("manifest-bounded.json", "profile.json"):
        (opt.dest / name).write_bytes(files[name])
    receipt = {path: {"bytes": len(raw), "sha256": sha(raw)} for path, raw in sorted(files.items())}
    (opt.dest / "build.json").write_bytes(as_json(receipt))
    package = opt.dest / (BASE + ".zip")
    with zipfile.ZipFile(package, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path, raw in sorted(files.items()):
            item = zipfile.ZipInfo(path, date_time=(2026, 12, 21, 0, 0, 0))
            item.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(item, raw)
    print(package, sha(package.read_bytes()))
    print("build.json", sha((opt.dest / "build.json").read_bytes()))


if __name__ == "__main__":
    main()

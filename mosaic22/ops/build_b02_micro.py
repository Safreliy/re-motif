"""Seal the independently audited B-02 unpack-only CUDA micro test."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile

from build_draft import OPS
from build_smoke import as_json, git_blob, sha

BASE = "B-02-exact-unpack-micro"
REVISION = "9ed2925"
QUEUE_REVISION = "11982bc"
LOCK = "mosaic22/b_unpack/protocol.json"
KERNEL = "mosaic22/b_unpack/exact_unpack.cu"
NVRTC = "mosaic22/profile/nvrtc_qmv.py"
PROTOCOL = "mosaic22/protocol.json"


def load_code():
    paths = (PROTOCOL, LOCK, KERNEL, "mosaic22/draft/verify.py", "mosaic22/b_confirm/worker.py",
             "mosaic22/b_confirm/preflight.py", "mosaic22/c_spec/worker.py", "mosaic22/c_spec/drift_plan.py",
             "mosaic22/external/e02_main.py", "mosaic22/external/e02_admission.py",
             *(f"mosaic22/b_unpack/{name}.py" for name in ("worker", "unpack", "micro", "micro_plan")),
             *(f"mosaic22/model/{name}.py" for name in ("runtime", "smoke", "worker", "target")))
    files = {path: git_blob(REVISION, path) for path in paths}
    files[NVRTC] = Path(NVRTC).read_bytes()
    expected = {LOCK: "8c6fbff0", KERNEL: "7321ab96", NVRTC: "ab79c5be",
                "mosaic22/b_unpack/worker.py": "77f14d1b", "mosaic22/b_unpack/micro.py": "9c50d284",
                "mosaic22/b_unpack/micro_plan.py": "032796a7"}
    for path, digest in expected.items():
        if not sha(files[path]).startswith(digest):
            raise RuntimeError(f"B-02 file differs from the code reviewed by the auditor: {path}")
    for name in OPS:
        path = f"mosaic22/ops/{name}"
        files[path] = git_blob(QUEUE_REVISION, path)
    files["B02-unpack-lock.json"] = files.pop(LOCK)
    files["protocol.json"] = files.pop(PROTOCOL)
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dest", "proof", "smoke"):
        parser.add_argument("--" + name, required=True, type=Path)
    opt = parser.parse_args()
    files = load_code()
    smoke = opt.smoke.read_bytes()
    if json.loads(smoke)["status"] != "pass":
        raise RuntimeError("Both original smoke arms must pass before B-02")
    files["proof.json"] = opt.proof.read_bytes()
    files["profile.json"] = as_json({
        "revision": REVISION, "scope": "One numeric CUDA micro check, no whole-model timing",
        "smoke_sha256": sha(smoke), "files": {p: sha(b) for p, b in sorted(files.items())},
    })
    work = opt.dest / "meta"
    for name, data in files.items():
        path = work / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    plans = (opt.dest / "plans").resolve()
    args = [sys.executable, "-B", "-m", "mosaic22.b_unpack.micro_plan", "--out", str(plans),
            "--profile", "profile.json", "--proof", "proof.json", "--protocol", "protocol.json",
            "--unpack-lock", "B02-unpack-lock.json", "--deploy-relative", BASE]
    subprocess.run(args, cwd=work, check=True, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
    plan = json.loads((plans / "manifest.json").read_bytes())
    # Use the measured J30 reserved envelope from the P01 diagnostic on this host.
    plan.update(minimum_free_vram_bytes=14870904832, minimum_free_host_bytes=2**31)
    files["manifest-bounded.json"] = as_json(plan)
    files["cases.json"] = (plans / "cases.json").read_bytes()
    (opt.dest / "manifest-bounded.json").write_bytes(files["manifest-bounded.json"])
    seal = {name: {"bytes": len(raw), "sha256": sha(raw)} for name, raw in sorted(files.items())}
    (opt.dest / "build.json").write_bytes(as_json(seal))
    with zipfile.ZipFile(opt.dest / (BASE + ".zip"), "w") as archive:
        for name, raw in sorted(files.items()):
            item = zipfile.ZipInfo(name, date_time=(2026, 12, 21, 0, 0, 0))
            item.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(item, raw)
    print(BASE, sha((opt.dest / "build.json").read_bytes()), seal["manifest-bounded.json"]["sha256"])


if __name__ == "__main__":
    main()

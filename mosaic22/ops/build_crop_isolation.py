"""Seal the single P01 retained-state diagnostic, separate from timing claims."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile

from build_draft import OPS, ROOT
from build_smoke import as_json, git_blob, sha

REVISION = "73b77b7"
BASE = "D02-CROP-ISOLATION-01"
CODE = "mosaic22/c_spec/crop_isolation"
LOCK = CODE + "_protocol.json"
WORKER = CODE + "_worker.py"
PROTOCOL = "mosaic22/protocol.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dest", "fixture", "proof", "smoke", "predecessor"):
        parser.add_argument("--" + name, required=True, type=Path)
    opt = parser.parse_args()
    paths = (PROTOCOL, LOCK, WORKER, CODE + ".py", CODE + "_plan.py",
             "mosaic22/a_fp8/worker.py", "mosaic22/c_spec/worker.py", "mosaic22/c_spec/drift_plan.py",
             "mosaic22/draft/verify.py",
             *(f"mosaic22/model/{name}.py" for name in ("runtime", "smoke", "worker", "target")))
    files = {path: git_blob(REVISION, path) for path in paths}
    definition = json.loads(files[LOCK])
    previous_sha = sha(opt.predecessor.read_bytes())
    if (not sha(files[LOCK]).startswith("944dbd9d") or not sha(files[WORKER]).startswith("4b214001")
            or not sha(files[CODE + "_plan.py"]).startswith("625108e9")
            or definition["predecessor"]["receipt_sha256"] != previous_sha
            or definition["runtime_sha256"]["runtime.py"] != sha(files["mosaic22/model/runtime.py"])):
        raise RuntimeError("Wrong crop isolation artifact or prior boundary case")
    for name in OPS:
        path = f"mosaic22/ops/{name}"
        files[path] = Path(path).read_bytes()
    files["profile.json"] = as_json({
        "revision": REVISION, "smoke_sha256": sha(opt.smoke.read_bytes()), "predecessor_sha256": previous_sha,
        "files": {path: sha(data) for path, data in sorted(files.items())},
    })
    files["proof.json"] = opt.proof.read_bytes()
    meta = opt.dest / "meta"
    for name, data in files.items():
        path = meta / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    plans = (opt.dest / "plans").resolve()
    args = [sys.executable, "-B", "-m", "mosaic22.c_spec.crop_isolation_plan",
            "--out", str(plans), "--profile", "profile.json", "--proof", "proof.json",
            "--protocol", PROTOCOL, "--diagnostic", LOCK, "--p01", str(opt.fixture.resolve())]
    subprocess.run(args, cwd=meta, check=True, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
    plan = json.loads((plans / f"{BASE}.json").read_bytes())
    files["cases.json"] = (plans / f"{BASE}.cases.json").read_bytes()
    plan["protocol"] = f"{BASE}/{PROTOCOL}"
    plan["proof"] = f"{BASE}/proof.json"
    prefix = f"{ROOT}/{BASE}"
    plan["command"][2] = f"{prefix}/{WORKER}"
    values = {"--inputs": f"{ROOT}/S-open-v3/open", "--binding": f"{prefix}/profile.json",
              "--dev": f"{prefix}/{LOCK}", "--cases": f"{prefix}/cases.json"}
    for flag, value in values.items():
        plan["command"][plan["command"].index(flag) + 1] = value
    files["manifest-bounded.json"] = as_json(plan)
    seal = {name: {"bytes": len(data), "sha256": sha(data)} for name, data in sorted(files.items())}
    (opt.dest / "build.json").write_bytes(as_json(seal))
    with zipfile.ZipFile(opt.dest / (BASE + ".zip"), "w") as archive:
        for name, data in sorted(files.items()):
            item = zipfile.ZipInfo(name, date_time=(2026, 12, 21, 0, 0, 0))
            item.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(item, data)
    print(BASE, seal["manifest-bounded.json"]["sha256"], sha((opt.dest / "build.json").read_bytes()))


if __name__ == "__main__":
    main()

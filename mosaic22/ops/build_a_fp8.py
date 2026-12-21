"""Seal the isolated FP8 L0 load-once and B1/B4 teacher-forced diagnostic."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile

from build_draft import OPS, ROOT
from build_smoke import as_json, git_blob, sha

COMMIT = "a3fb2bf"
BASE = "A-FP8-L0-01"
PROTOCOL = "mosaic22/protocol.json"
LOCK = "mosaic22/a_fp8/protocol.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dest", "fixtures", "smoke", "proof"):
        parser.add_argument("--" + name, type=Path, required=True)
    opt = parser.parse_args()
    meta = opt.dest / "meta"
    meta.mkdir(parents=True, exist_ok=True)
    paths = (PROTOCOL, LOCK, "mosaic22/a_fp8/plan.py", "mosaic22/a_fp8/probe.py",
             "mosaic22/a_fp8/worker.py", "mosaic22/model/runtime.py", "mosaic22/model/worker.py",
             "mosaic22/model/smoke.py", "mosaic22/q_open/plan.py", "mosaic22/model/target.py",
             "mosaic22/draft/verify.py")
    files = {path: git_blob(COMMIT, path) for path in paths}
    if (not sha(files["mosaic22/a_fp8/worker.py"]).startswith("4f1d3eaa")
            or not sha(files["mosaic22/a_fp8/probe.py"]).startswith("8a0ae375")):
        raise RuntimeError("Unaudited A-FP8 worker or probe")
    for path in OPS:
        path = f"mosaic22/ops/{path}"
        files[path] = Path(path).read_bytes()
    source = json.loads(files[LOCK])
    for row in source["sources"]:
        name = row["id"] + ".json"
        data = (opt.fixtures / name).read_bytes()
        if sha(data) != row["file_sha256"]:
            raise RuntimeError("Open A-FP8 source changed")
        files["sources/" + name] = data
    proof = json.loads(opt.proof.read_bytes())
    if proof["decision"] != "GO only after exact package review" or len(source["sources"]) != 4:
        raise RuntimeError("Expected bounded four-source A-FP8 scope")
    files["proof.json"] = opt.proof.read_bytes()
    files["profile.json"] = as_json(
        {"commit": COMMIT, "scope": "Only real layer 0, FP8 source expands to BF16, one load, no generation",
         "smoke_sha256": sha(opt.smoke.read_bytes()), "files": {p: sha(b) for p, b in sorted(files.items())}}
    )
    for path, data in files.items():
        local = meta / path
        local.parent.mkdir(parents=True, exist_ok=True)
        local.write_bytes(data)
    command = [sys.executable, "-B", "-m", "mosaic22.a_fp8.plan", "--out",
               str((opt.dest / "plans").resolve()), "--profile", "profile.json", "--proof", "proof.json",
               "--protocol", PROTOCOL, "--probe-lock", LOCK, "--source-dir", "sources"]
    subprocess.run(command, cwd=meta, check=True, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
    plan = json.loads((opt.dest / f"plans/{BASE}.json").read_bytes())
    files["case.json"] = (opt.dest / f"plans/{BASE}.case.json").read_bytes()
    plan["protocol"] = f"{BASE}/{PROTOCOL}"
    plan["proof"] = f"{BASE}/proof.json"
    prefix = f"{ROOT}/{BASE}"
    plan["command"][2] = f"{prefix}/mosaic22/a_fp8/worker.py"
    paths = {"--binding": f"{prefix}/profile.json", "--probe-lock": f"{prefix}/{LOCK}",
             "--source-dir": f"{prefix}/sources", "--case": f"{prefix}/case.json"}
    for flag, value in paths.items():
        plan["command"][plan["command"].index(flag) + 1] = value
    files["manifest-bounded.json"] = as_json(plan)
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
    print("manifest-bounded.json", receipt["manifest-bounded.json"]["sha256"],
          "build.json", sha((opt.dest / "build.json").read_bytes()))


if __name__ == "__main__":
    main()

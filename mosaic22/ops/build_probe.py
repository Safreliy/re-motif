"""Package separate bounded fused-only, rollback boundary, and EOS diagnostics."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile

from build_draft import OPS, ROOT
from build_smoke import as_json, git_blob, sha

REVISIONS = {"fused": "22b7042", "native_boundary": "cce6155", "forced_native_reject": "cce6155"}
PROTOCOL = "mosaic22/protocol.json"
DEV = "mosaic22/draft/dev.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dest", "proof", "smoke"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--arm", choices=REVISIONS, required=True)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--micro-case", type=Path)
    opt = parser.parse_args()
    version = REVISIONS[opt.arm]
    opt.dest.mkdir(parents=True, exist_ok=True)
    paths = [
        PROTOCOL, DEV, "mosaic22/c_spec/b_fused_protocol.json", "mosaic22/c_spec/d02-protocol.json",
        *(f"mosaic22/c_spec/{name}.py" for name in
          ("probe_plan", "worker", "boundary", "native_train", "native_verify", "tiny")
          if name != "boundary" or version == "cce6155"),
        *(f"mosaic22/draft/{name}.py" for name in ("dev_inputs", "graph", "phase_budget", "power", "verify")),
        *(f"mosaic22/model/{name}.py" for name in
          ("runtime", "smoke", "worker", "target", "fast_route", "fused_experts")),
    ]
    listed = set(subprocess.check_output(
        ["git", "ls-tree", "-r", "--name-only", version, "mosaic22"], text=True
    ).splitlines())
    files = {path: git_blob(version, path) for path in paths if path in listed}
    worker_sha = sha(files["mosaic22/c_spec/worker.py"])
    expected = "817ee3eb" if opt.arm == "fused" else "9917a6cf"
    if not worker_sha.startswith(expected):
        raise RuntimeError("Unexpected peer-reviewed probe worker")
    for path in OPS:
        path = f"mosaic22/ops/{path}"
        files[path] = Path(path).read_bytes()
    if opt.arm == "fused":
        if opt.micro_case is None:
            raise RuntimeError("Fused-only whole-model probe needs numeric micro evidence")
        raw = opt.micro_case.read_bytes()
        brief = json.loads(raw)["row"]
        if brief["numerical_pass"] is not True:
            raise RuntimeError("Numeric micro rejected the fused operator")
        for path in ("mosaic22/profile/nvrtc_qmv.py", "mosaic22/profile/fused_qmv.cu"):
            files[path] = Path(path).read_bytes()
        if sha(files["mosaic22/profile/fused_qmv.cu"]) != brief["kernel_sha256"]:
            raise RuntimeError("Fused source differs from the measured operator")
    files["proof.json"] = opt.proof.read_bytes()
    files["profile.json"] = as_json(
        {"commit": version, "arm": opt.arm, "smoke_sha256": sha(opt.smoke.read_bytes()),
         "micro_case_sha256": sha(opt.micro_case.read_bytes()) if opt.micro_case else None,
         "files": {p: sha(b) for p, b in sorted(files.items())}}
    )

    meta = opt.dest / "meta"
    for path, data in files.items():
        local = meta / path
        local.parent.mkdir(parents=True, exist_ok=True)
        local.write_bytes(data)
    fixture_flag = "--open-q-eos" if opt.arm == "forced_native_reject" else "--prefix"
    command = [sys.executable, "-B", "-m", "mosaic22.c_spec.probe_plan", "--out",
               str((opt.dest / "plans").resolve()), "--profile", "profile.json", "--proof", "proof.json",
               "--protocol", PROTOCOL, "--dev", DEV, fixture_flag, str(opt.fixture.resolve()),
               "--arm", opt.arm, "--startup-s", "120", "--series-s", "600"]
    if opt.arm == "fused":
        command += ["--nvrtc", "mosaic22/profile/nvrtc_qmv.py"]
    subprocess.run(command, cwd=meta, check=True, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
    plan_path, = [x for x in (opt.dest / "plans").glob("*.json") if not x.name.endswith(".cases.json")]
    plan = json.loads(plan_path.read_bytes())
    base, suffix = plan["package_id"].rsplit("-", 1)
    if suffix != "bounded":
        raise RuntimeError("Candidate is not a bounded package")
    case_path = plan_path.with_suffix(".cases.json")
    files["cases.json"] = case_path.read_bytes()
    prefix = f"{ROOT}/{base}"
    plan["protocol"] = f"{base}/{PROTOCOL}"
    plan["proof"] = f"{base}/proof.json"
    plan["command"][2] = f"{prefix}/mosaic22/c_spec/worker.py"
    paths = {"--inputs": f"{ROOT}/S-open-v3/open", "--binding": f"{prefix}/profile.json",
             "--dev": f"{prefix}/{DEV}", "--cases": f"{prefix}/cases.json"}
    if opt.arm == "fused":
        paths["--nvrtc"] = f"{prefix}/mosaic22/profile/nvrtc_qmv.py"
    for flag, value in paths.items():
        plan["command"][plan["command"].index(flag) + 1] = value
    files["manifest-bounded.json"] = as_json(plan)
    for name in ("manifest-bounded.json", "profile.json"):
        (opt.dest / name).write_bytes(files[name])
    receipt = {path: {"bytes": len(raw), "sha256": sha(raw)} for path, raw in sorted(files.items())}
    (opt.dest / "build.json").write_bytes(as_json(receipt))
    package = opt.dest / (base + ".zip")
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

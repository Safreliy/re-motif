"""Bind the separately approved, open oracle verification ceiling."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import zipfile

from build_draft import COMMIT, OPS, ROOT
from build_smoke import as_json, git_blob, sha

BASE = "C-ORACLE-01"
ORACLE_COMMIT = "d968e3f"
TOOL_SHA = "2df2d857d1569b2c02ebc1463b0cf270a42ff432a98364c72df291ff43189bfc"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dest", "fixture", "smoke", "proof"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    args.dest.mkdir(parents=True, exist_ok=True)
    gen = args.dest / "make_cases.py"
    source = git_blob(ORACLE_COMMIT, "mosaic22/c_spec/make_cases.py")
    if sha(source) != TOOL_SHA:
        raise RuntimeError("Oracle case generator changed")
    gen.write_bytes(source)
    case_file = args.dest / "cases.json"
    subprocess.run([sys.executable, "-B", str(gen), "--p02", str(args.fixture),
                    "--out", str(case_file)], check=True)
    cases = json.loads(case_file.read_bytes())
    if len(cases) != 5 or {case["k"] for case in cases} != {1, 2, 3, 4, 8} or any(
        case["steps"] != 16 or case["context"] != 256 or case["arm"] != "oracle"
        for case in cases
    ):
        raise RuntimeError("Unexpected oracle scope")
    files = {"mosaic22/protocol.json": git_blob(COMMIT, "mosaic22/protocol.json"),
             "cases.json": case_file.read_bytes(), "proof.json": args.proof.read_bytes(),
             "pilot/P02.json": args.fixture.read_bytes()}
    for path in OPS:
        files["mosaic22/ops/" + path] = Path("mosaic22/ops", path).read_bytes()
    for folder, entries in (
        ("model", ("fast_route", "runtime", "smoke", "target", "worker")),
        ("draft", ("dev_inputs", "graph", "phase_budget", "train", "verify", "worker")),
    ):
        for name in entries:
            path = f"mosaic22/{folder}/{name}.py"
            files[path] = git_blob(COMMIT, path)
    dev = "mosaic22/draft/dev.json"
    files[dev] = git_blob(COMMIT, dev)
    if sha(files["pilot/P02.json"]) != json.loads(files[dev])["pilot"]["case_file_sha256"]["P02"]:
        raise RuntimeError("Oracle P02 source binding mismatch")
    profile = "profile.json"
    files[profile] = as_json(
        {"definition": "ideal proposal availability excluded from oracle decode time",
         "generator_sha256": TOOL_SHA, "frozen_smoke_sha256": sha(args.smoke.read_bytes()),
         "bound_files": {path: sha(raw) for path, raw in sorted(files.items())}}
    )
    prefix = f"{ROOT}/{BASE}"
    files["manifest-bounded.json"] = as_json({
        "package_id": BASE + "-bounded", "stage": "bounded", "mode": "fixed",
        "protocol": f"{BASE}/mosaic22/protocol.json", "protocol_sha256": sha(files["mosaic22/protocol.json"]),
        "proof": f"{BASE}/proof.json", "proof_sha256": sha(files["proof.json"]),
        "profile_sha256": sha(files[profile]), "require_match": True, "timeout_s": 180,
        "startup_s": 120, "series_s": 1400, "required_tokens": 17, "planned_tasks": 5,
        "tasks": cases, "command": [
            "D:/MosaicXI/env/Scripts/python.exe", "-IB", "-u",
            f"{prefix}/mosaic22/draft/worker.py", "--root", ROOT, "--inputs", f"{ROOT}/S-open-v3/open",
            "--binding", f"{prefix}/{profile}", "--binding-sha256", sha(files[profile]),
            "--dev", f"{prefix}/{dev}", "--dev-sha256", sha(files[dev]),
            "--cases", f"{prefix}/cases.json", "--cases-sha256", sha(files["cases.json"]),
            "--pilot", f"{prefix}/pilot", "--checkpoints", f"{ROOT}/checkpoints",
        ],
    })
    for name in ("manifest-bounded.json", profile):
        (args.dest / name).write_bytes(files[name])
    receipt = {path: {"bytes": len(raw), "sha256": sha(raw)} for path, raw in sorted(files.items())}
    (args.dest / "build.json").write_bytes(as_json(receipt))
    package = args.dest / (BASE + ".zip")
    with zipfile.ZipFile(package, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path, raw in sorted(files.items()):
            item = zipfile.ZipInfo(path, date_time=(2026, 12, 21, 0, 0, 0))
            item.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(item, raw)
    print(package, sha(package.read_bytes()))
    print("build.json", sha((args.dest / "build.json").read_bytes()))


if __name__ == "__main__":
    main()

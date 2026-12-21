"""Seal the open, receipt-bound P01 logits diagnostic as a new independent package."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

from build_draft import OPS, ROOT
from build_smoke import as_json, git_blob, sha

COMMIT = "18c3955"
BASE = "P01-IDX8-DRIFT-01"
PROTOCOL = "mosaic22/protocol.json"
DEV = "mosaic22/draft/dev.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dest", "fixture", "fast-route", "suffix", "smoke", "proof"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--repair", action="store_true", help="Build separate DRIFT-02 after the missing import")
    opt = parser.parse_args()
    base = "P01-IDX8-DRIFT-02" if opt.repair else BASE
    meta = opt.dest / "meta"
    meta.mkdir(parents=True, exist_ok=True)
    paths = (PROTOCOL, DEV, "mosaic22/c_spec/drift-protocol.json",
             *(f"mosaic22/c_spec/{name}.py" for name in ("drift_plan", "drift", "drift_worker", "worker")),
             *(f"mosaic22/model/{name}.py" for name in ("runtime", "target", "smoke", "worker", "fast_route")),
             *(f"mosaic22/draft/{name}.py" for name in ("verify", "phase_budget")))
    files = {path: git_blob(COMMIT, path) for path in paths}
    if opt.repair:
        path = "mosaic22/c_spec/boundary.py"
        files[path] = git_blob(COMMIT, path)
    if (not sha(files["mosaic22/c_spec/drift_worker.py"]).startswith("feaaccf3")
            or not sha(files["mosaic22/c_spec/drift.py"]).startswith("103b14e1")):
        raise RuntimeError("Drift worker differs from the independent timeout review")
    for path in OPS:
        path = f"mosaic22/ops/{path}"
        files[path] = Path(path).read_bytes()
    files["proof.json"] = opt.proof.read_bytes()
    files["profile.json"] = as_json(
        {"commit": COMMIT, "scope": "Existing P01 divergence, no renewed speed trial",
         **({"predecessor": BASE, "change": "Include the missing import boundary.py"} if opt.repair else {}),
         "smoke_sha256": sha(opt.smoke.read_bytes()), "files": {p: sha(b) for p, b in sorted(files.items())}}
    )
    for path, data in files.items():
        local = meta / path
        local.parent.mkdir(parents=True, exist_ok=True)
        local.write_bytes(data)
    local_args = [sys.executable, "-B", "-m", "mosaic22.c_spec.drift_plan",
                  "--out", str((opt.dest / "plans").resolve()), "--profile", "profile.json",
                  "--proof", "proof.json", "--protocol", PROTOCOL, "--dev", DEV,
                  "--p01", str(opt.fixture.resolve()), "--fast-route", str(opt.fast_route.resolve()),
                  "--suffix", str(opt.suffix.resolve()), "--startup-s", "120", "--series-s", "600"]
    subprocess.run(local_args, cwd=meta, check=True, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
    plan = json.loads((opt.dest / f"plans/{BASE}.json").read_bytes())
    files["cases.json"] = (opt.dest / f"plans/{BASE}.cases.json").read_bytes()
    if opt.repair:
        cases = json.loads(files["cases.json"])
        case, = cases
        case["case_id"] = base + "/diagnostic"
        files["cases.json"] = as_json(cases)
        plan["package_id"] = base
        plan["tasks"] = cases
        plan["command"][plan["command"].index("--cases-sha256") + 1] = sha(files["cases.json"])
    prefix = f"{ROOT}/{base}"
    plan["protocol"] = f"{base}/{PROTOCOL}"
    plan["proof"] = f"{base}/proof.json"
    plan["command"][2] = f"{prefix}/mosaic22/c_spec/drift_worker.py"
    paths = {"--inputs": f"{ROOT}/S-open-v3/open", "--binding": f"{prefix}/profile.json",
             "--dev": f"{prefix}/{DEV}", "--cases": f"{prefix}/cases.json"}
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
    if opt.repair:
        with tempfile.TemporaryDirectory(prefix="mosaic22-drift-import-") as temp:
            with zipfile.ZipFile(package) as archive:
                archive.extractall(temp)
            check = (
                "import importlib.util, sys, types; sys.path.insert(0, sys.argv[1]); "
                "missing_torch = importlib.util.find_spec('torch') is None\n"
                "if missing_torch:\n"
                " module = sys.modules['torch'] = types.ModuleType('torch')\n"
                " module.inference_mode = lambda: (lambda fn: fn)\n"
                "from mosaic22.c_spec import boundary, drift, drift_worker; "
                "from mosaic22.model import target; "
                "from pathlib import Path; "
                "assert all(Path(item.__file__).is_relative_to(Path(sys.argv[1])) "
                "for item in (boundary, drift, drift_worker, target)); "
                "print('isolated package imports passed; stubbed torch:', missing_torch)"
            )
            subprocess.run([sys.executable, "-IB", "-c", check, temp], cwd=temp, check=True)
    print(package, sha(package.read_bytes()))
    print("manifest-bounded.json", receipt["manifest-bounded.json"]["sha256"],
          "build.json", sha((opt.dest / "build.json").read_bytes()))


if __name__ == "__main__":
    main()

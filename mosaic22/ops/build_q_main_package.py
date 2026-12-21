"""Package one authorized Q phase, preserving profile and prior SHA bindings."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile

from build_draft import OPS
from build_smoke import as_json, git_blob, sha

REVISION = "2e01d60"
SIZING_REVISION = "e390242"
QUEUE_REVISION = "11982bc"
JOINT = "mosaic22/q_open/joint-sizing-open.json"
GENERATION = "mosaic22/q_open/generation-sizing-open.json"
PROFILES = ("shared2001-sql", "dp6-sql", "dp6-python", "shared2001-python",
            "shared2001-documents", "dp6-documents")


def load_code():
    paths = ("mosaic22/protocol.json", "mosaic22/draft/verify.py", "mosaic22/c_spec/worker.py",
             "mosaic22/external/e02_main.py", "mosaic22/external/e02_admission.py",
             *(f"mosaic22/q_open/{name}.py" for name in ("main_plan", "main_worker", "main_admission")),
             *(f"mosaic22/model/{name}.py" for name in ("runtime", "smoke", "worker", "target")))
    files = {path: git_blob(REVISION, path) for path in paths}
    pinned = {"mosaic22/q_open/main_plan.py": "4265d883", "mosaic22/q_open/main_worker.py": "d3049d9a"}
    for path, digest in pinned.items():
        if not sha(files[path]).startswith(digest):
            raise RuntimeError(f"Different Q code than the reviewed revision: {path}")
    for path in (JOINT, GENERATION):
        files[path] = git_blob(SIZING_REVISION, path)
    for name in OPS:
        path = f"mosaic22/ops/{name}"
        files[path] = git_blob(QUEUE_REVISION, path)
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dest", "requests", "proof", "prior-staging", "prior-receipts",
                 "operator-preflight", "runner-audit"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--phase", required=True, choices=("generation", "reference_nll"))
    for name in ("reference-release", "reference-tokens", "generation-receipts"):
        parser.add_argument("--" + name, type=Path)
    opt = parser.parse_args()
    opt.dest.resolve().relative_to(Path("scratch").resolve())
    is_nll = opt.phase == "reference_nll"
    extras = (opt.reference_release, opt.reference_tokens, opt.generation_receipts)
    if (is_nll and not all(extras)) or (not is_nll and any(extras)):
        raise RuntimeError("Reference answers may only enter the separately released NLL phase")
    base = "Q-main-nll-v1" if is_nll else "Q-main-generation-v1"
    files = load_code()
    files["proof.json"] = opt.proof.read_bytes()
    proof = json.loads(files["proof.json"])
    preflight = opt.operator_preflight.read_bytes()
    if (proof["decision"] != "GO" or proof["runner_audit_sha256"] != sha(opt.runner_audit.read_bytes())
            or proof["operator_preflight_sha256"] != sha(preflight) or json.loads(preflight)["pass"] is not True):
        raise RuntimeError("The issued Q proof is not bound to preflight and independent runner audit")
    prior_base = "Q-OPEN-d8131da-nll" if is_nll else "Q-OPEN-d8131da-pilot"
    prior_args = []
    with zipfile.ZipFile(opt.prior_staging / (prior_base + ".zip")) as archive:
        for profile in PROFILES:
            name = f"profile-{profile}.json"
            files[name] = archive.read(name)
            prior = (opt.prior_receipts / profile / "terminal.json").resolve(strict=True)
            prior_args += ["--prior", profile, name, str(prior)]
    if is_nll:
        files["reference-release.json"] = opt.reference_release.read_bytes()
    meta = opt.dest / "meta"
    for name, data in files.items():
        path = meta / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    plans = (opt.dest / "plans").resolve()
    args = [sys.executable, "-B", "-m", "mosaic22.q_open.main_plan", "--joint", JOINT,
            "--generation-sizing", GENERATION, "--proof", "proof.json", "--requests", str(opt.requests.resolve()),
            "--out", str(plans), "--deploy-relative", base, "--phase", opt.phase, *prior_args]
    if is_nll:
        args += ["--reference-release", "reference-release.json", "--reference-tokens", str(opt.reference_tokens.resolve())]
        for profile in PROFILES:
            terminal = (opt.generation_receipts / profile / "terminal.json").resolve(strict=True)
            args += ["--generation-terminal", profile, str(terminal)]
    subprocess.run(args, cwd=meta, check=True, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
    for profile in PROFILES:
        for name in (f"manifest-{profile}.json", f"cases-{profile}.json"):
            files[name] = (plans / name).read_bytes()
    seal = {name: {"bytes": len(raw), "sha256": sha(raw)} for name, raw in sorted(files.items())}
    (opt.dest / "build.json").write_bytes(as_json(seal))
    with zipfile.ZipFile(opt.dest / (base + ".zip"), "w") as archive:
        for name, raw in sorted(files.items()):
            item = zipfile.ZipInfo(name, date_time=(2026, 12, 21, 0, 0, 0))
            item.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(item, raw)
    print(base, sha((opt.dest / "build.json").read_bytes()))


if __name__ == "__main__":
    main()

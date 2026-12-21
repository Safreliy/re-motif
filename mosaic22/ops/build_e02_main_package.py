"""Package the authorized E-02 panel with the three reviewed open preparation profiles."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile

from build_draft import OPS
from build_smoke import as_json, git_blob, sha

BASE = "E-02-main-v1"
REVISION = "5a8bd8a"
SIZING_REVISION = "2033d13"
QUEUE_REVISION = "fc33aac"
LAYERS = (0, 20, 39)
OPEN = "mosaic22/external/e02-open.json"
SIZING = "mosaic22/external/e02-sizing-open.json"


def open_code():
    modules = {
        "model": ("runtime.py", "smoke.py", "worker.py", "target.py"),
        "draft": ("dev_inputs.py", "verify.py"),
        "external": ("e02_worker.py", "e02_main.py", "e02_admission.py", "e02-open.json",
                     "e02-protocol.json", "codec.py", "partial.py", "full_layer.py", "layout.py"),
    }
    files = {f"mosaic22/{folder}/{name}": git_blob(REVISION, f"mosaic22/{folder}/{name}")
             for folder, names in modules.items() for name in names}
    known = {"mosaic22/external/e02_worker.py": "0c4d7bf4", "mosaic22/external/e02_main.py": "fd8b4bed",
             OPEN: "ee86235a", "mosaic22/external/e02-protocol.json": "62c61a06"}
    for path, digest in known.items():
        if not sha(files[path]).startswith(digest):
            raise RuntimeError(f"Different E-02 artifact than the reviewed revision: {path}")
    files[SIZING] = git_blob(SIZING_REVISION, SIZING)
    for name in OPS:
        path = f"mosaic22/ops/{name}"
        files[path] = git_blob(QUEUE_REVISION, path)
    return files


def write_files(directory, files):
    for name, data in files.items():
        path = directory / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dest", "fixtures", "proof", "release", "operator-preflight", "runner-audit"):
        parser.add_argument("--" + name, required=True, type=Path)
    opt = parser.parse_args()
    opt.dest.resolve().relative_to(Path("scratch").resolve())
    files = open_code()
    release_proof = opt.proof.read_bytes()
    proof = json.loads(release_proof)
    preflight = opt.operator_preflight.read_bytes()
    if (proof["decision"] != "GO" or proof["runner_audit_sha256"] != sha(opt.runner_audit.read_bytes())
            or proof["operator_preflight_sha256"] != sha(preflight) or json.loads(preflight)["pass"] is not True):
        raise RuntimeError("The issued E-02 proof is not bound to preflight and independent runner audit")
    files["proof.json"] = release_proof
    open_lock = json.loads(files[OPEN])
    for split in ("train", "pilot"):
        for record in open_lock["split"][split]:
            name = record["id"] + ".json"
            raw = (opt.fixtures / split / name).read_bytes()
            if sha(raw) != record["file_sha256"]:
                raise RuntimeError(f"Previously reviewed open fixture changed: {name}")
            files[f"source/{split}/{name}"] = raw
    profiles = []
    for layer in LAYERS:
        prior = Path(f"mosaic22/results/E-02-L{layer}-open-pilot").resolve()
        files[f"profile-L{layer}.json"] = (prior / "plans/profile.json").read_bytes()
        profiles += ["--profile", str(layer), f"profile-L{layer}.json", str(prior / "pilot/terminal.json")]
    meta = opt.dest / "meta"
    write_files(meta, files)
    eval_path = opt.release.resolve(strict=True) / "manifest.json"
    eval_manifest = eval_path.read_bytes()
    if sha(eval_manifest) != proof["evaluation_manifest_sha256"]:
        raise RuntimeError("The released E-02 manifest differs from the issued proof")
    plans = (opt.dest / "plans").resolve()
    args = [sys.executable, "-B", "-m", "mosaic22.external.e02_main", "--sizing", SIZING,
            "--proof", "proof.json", "--evaluation-lock", str(eval_path), "build", "--out", str(plans),
            "--deploy-relative", BASE, *profiles]
    subprocess.run(args, cwd=meta, check=True, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
    for layer in LAYERS:
        case_name = f"cases-L{layer}.json"
        files[case_name] = (plans / case_name).read_bytes()
    for layer in LAYERS:
        name = f"manifest-L{layer}.json"
        files[name] = (plans / name).read_bytes()
        (opt.dest / name).write_bytes(files[name])
    files["eval/manifest.json"] = eval_manifest
    for row in json.loads(eval_manifest):
        name = row["id"] + ".json"
        raw = (opt.release / name).read_bytes()
        if sha(raw) != row["file_sha256"]:
            raise RuntimeError(f"The released E-02 file changed: {name}")
        files[f"eval/{name}"] = raw
    seal = {name: {"bytes": len(raw), "sha256": sha(raw)} for name, raw in sorted(files.items())}
    (opt.dest / "build.json").write_bytes(as_json(seal))
    with zipfile.ZipFile(opt.dest / (BASE + ".zip"), "w") as archive:
        for name, raw in sorted(files.items()):
            item = zipfile.ZipInfo(name, date_time=(2026, 12, 21, 0, 0, 0))
            item.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(item, raw)
    print(BASE, sha((opt.dest / "build.json").read_bytes()))
    for layer in LAYERS:
        print(layer, seal[f"manifest-L{layer}.json"]["sha256"])


if __name__ == "__main__":
    main()
